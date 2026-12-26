// CPU kernel of the Mamba-3 mixer (everything between the input and the output projection), fused per sequence so that
// all intermediates stay in cache, with a hand-written adjoint.
//
// Input row  p_t = [z (E) | x (E) | B (S) | C (S) | dt (H) | A (H) | trap (H) | speed (S/2)],  E = H * P
// Output row o_t = (y_t + D x_t) * silu(z_t)
//
// The state g[H][S][P] is kept in the local rotating frame:
//   u_t = alpha_t g_{t-1} + beta_t x_{t-1} k_{t-1}^T
//   g_t = Rot(-w_t dt_t) u_t + gamma_t x_t k_t^T
//   y_t = g_t q_t                                      k_t, q_t: normalized B, C of the token + bias of the head
//
// Build: g++ -Ofast -march=native -mprefer-vector-width=512 -fopenmp -shared -fPIC -Wno-psabi mamba3_cpu.cpp -o
// _mamba3_cpu.so
#include <cmath>
#include <cstring>
#include <vector>
#include <omp.h>
#if defined(__x86_64__)
#include <immintrin.h>
#endif
typedef float V __attribute__((vector_size(64), aligned(4)));
static inline float hsum(V a) {
#if defined(__AVX512F__)
    return _mm512_reduce_add_ps((__m512)a);
#else
    float s = 0;
    for (int i = 0; i < 16; i++) s += a[i];
    return s;
#endif
}
#if defined(__x86_64__)
#define FTZ _mm_setcsr(_mm_getcsr() | 0x8040)  // flush denormals: decayed states would otherwise be very slow
#else
#define FTZ
#endif

struct Buf {
    std::vector<float> g, u, c, s, kh, qh;
};
static void setup(Buf& b, int T, int H, int S, int P) {
    size_t n = (size_t)(T + 1) * H * S * P + 32;
    if (b.g.size() < n) {
        b.g.resize(n);
        b.u.resize(n);
    }
    b.c.resize(T * H * (S / 2 + 16));
    b.s.resize(T * H * (S / 2 + 16));
    b.kh.resize(T * H * S + 16);
    b.qh.resize(T * H * S + 16);
}

static void fwd_one(Buf& B, int T, int H, int P, int S, const float* v, const float* k, const float* kb, const float* q,
                    const float* qb, const float* al, const float* be, const float* ga, const float* w, const float* dt,
                    const float* g0, float* y) {
    const int m = S / 2, nv = P / 16;
    float *g = B.g.data(), *u = B.u.data(), *C = B.c.data(), *Sn = B.s.data(), *kh = B.kh.data(), *qh = B.qh.data();
    static thread_local std::vector<float> th;
    th.resize(T * H * m);
    for (int t = 0; t < T; t++)
        for (int h = 0; h < H; h++) {
            for (int j = 0; j < m; j++) th[(t * H + h) * m + j] = w[t * m + j] * dt[t * H + h];
            for (int s = 0; s < S; s++) {
                kh[(t * H + h) * S + s] = k[t * S + s] + kb[h * S + s];
                qh[(t * H + h) * S + s] = q[t * S + s] + qb[h * S + s];
            }
        }
    const int nt = T * H * m;
    for (int i = 0; i < nt; i++) C[i] = cosf(th[i]);
    for (int i = 0; i < nt; i++) Sn[i] = sinf(th[i]);
    const size_t st = (size_t)H * S * P;
    if (g0)
        memcpy(g, g0, st * 4);
    else
        memset(g, 0, st * 4);
    for (int t = 0; t < T; t++)
        for (int h = 0; h < H; h++) {
            const int i = t * H + h;
            const float* G0 = g + t * st + (size_t)h * S * P;
            float *G1 = g + (t + 1) * st + (size_t)h * S * P, *U = u + (t + 1) * st + (size_t)h * S * P;
            const float *kt = kh + i * S, *kp = t ? kh + (i - H) * S : nullptr, *qt = qh + i * S;
            for (int n = 0; n < nv; n++) {
                const V vt = *(const V*)(v + i * P + 16 * n), vp = t ? *(const V*)(v + (i - H) * P + 16 * n) : V{};
                const V gv = ga[i] * vt, bv = be[i] * vp;
                V acc = {};
                for (int j = 0; j < m; j++) {
                    const size_t a = (size_t)(2 * j) * P + 16 * n, b = a + P;
                    V ua = al[i] * *(const V*)(G0 + a), ub = al[i] * *(const V*)(G0 + b);
                    if (t) {
                        ua += bv * kp[2 * j];
                        ub += bv * kp[2 * j + 1];
                    }
                    const float c = C[i * m + j], s = Sn[i * m + j];
                    const V ra = ua * c + ub * s, rb = ub * c - ua * s;
                    *(V*)(U + a) = ra;
                    *(V*)(U + b) = rb;
                    const V na = ra + gv * kt[2 * j], nb = rb + gv * kt[2 * j + 1];
                    *(V*)(G1 + a) = na;
                    *(V*)(G1 + b) = nb;
                    acc += na * qt[2 * j] + nb * qt[2 * j + 1];
                }
                if (y) *(V*)(y + i * P + 16 * n) = acc;
            }
        }
}

struct Par {
    const float *Bw, *Cw, *Bb, *Cb, *dtb, *Ab, *wb, *D;
    float fl;
    int gate;
};
struct Core {
    std::vector<float> v, k, q, al, be, ga, w, dt, Ap, lam, nb, nc, y, gt, dgt, dv, dk, dq, dal, dbe, dga, dw, ddt;
    void size(int T, int H, int P, int S) {
        int E = H * P, m = S / 2;
        for (auto* a : {&v, &y, &gt, &dgt, &dv}) a->resize(T * E + 32);
        for (auto* a : {&k, &q, &dk, &dq}) a->resize(T * S + 32);
        for (auto* a : {&al, &be, &ga, &dt, &Ap, &lam, &dal, &dbe, &dga, &ddt}) a->resize(T * H + 32);
        w.resize(T * m + 32);
        dw.resize(T * m + 32);
        nb.resize(T + 16);
        nc.resize(T + 16);
    }
};
static void prep(Core& c, const Par& r, int T, int H, int P, int S, const float* p) {
    const int E = H * P, m = S / 2, G = r.gate ? E : 0, W = G + E + 2 * S + 3 * H + m;
    for (int t = 0; t < T; t++) {
        const float *a = p + t * W, *x = a + G, *B = x + E, *C = B + S, *d = C + S, *A = d + H, *tr = A + H,
                    *an = tr + H;
        float sb = 0, sc = 0;
        memcpy(&c.v[t * E], x, E * 4);
        for (int s = 0; s < S; s++) {
            sb += B[s] * B[s];
            sc += C[s] * C[s];
        }
        const float nb = 1.f / sqrtf(sb / S + 1e-5f), nc = 1.f / sqrtf(sc / S + 1e-5f);
        c.nb[t] = nb;
        c.nc[t] = nc;
        for (int s = 0; s < S; s++) {
            c.k[t * S + s] = B[s] * nb * r.Bw[s];
            c.q[t * S + s] = C[s] * nc * r.Cw[s];
        }
        for (int h = 0; h < H; h++) c.dt[t * H + h] = d[h] + r.dtb[h];
        for (int h = 0; h < H; h++) c.Ap[t * H + h] = A[h] + r.Ab[h];
        for (int h = 0; h < H; h++) c.lam[t * H + h] = tr[h];
        for (int j = 0; j < m; j++) c.w[t * m + j] = an[j] + r.wb[j];
    }
    const int n = T * H;
    float *dt = c.dt.data(), *Ap = c.Ap.data(), *lam = c.lam.data(), *al = c.al.data(), *w = c.w.data();
    for (int i = 0; i < n; i++) dt[i] = (dt[i] > 0 ? dt[i] : 0.f) + logf(1.f + expf(-fabsf(dt[i])));
    for (int i = 0; i < n; i++) {
        float s = (Ap[i] > 0 ? Ap[i] : 0.f) + logf(1.f + expf(-fabsf(Ap[i])));
        al[i] = expf(-(s > r.fl ? s : r.fl) * dt[i]);
    }
    for (int i = 0; i < n; i++) lam[i] = 1.f / (1.f + expf(-lam[i]));
    for (int i = 0; i < n; i++) {
        c.be[i] = al[i] * dt[i] * (1 - lam[i]);
        c.ga[i] = lam[i] * dt[i];
    }
    for (int i = 0; i < T * m; i++) w[i] = 3.14159265358979f * tanhf(w[i]);
    if (G)
        for (int t = 0; t < T; t++) {
            const float* z = p + t * W;
            float *g = &c.gt[t * E], *dg = &c.dgt[t * E];
            for (int e = 0; e < E; e++) {
                const float s = 1.f / (1.f + expf(-z[e]));
                g[e] = z[e] * s;
                dg[e] = s * (1.f + z[e] * (1.f - s));
            }
        }
}
extern "C" void mixer_fwd(long M, int T, int H, int P, int S, int gate, float fl, const float* p, const float* Bw,
                          const float* Cw, const float* Bb, const float* Cb, const float* dtb, const float* Ab,
                          const float* wb, const float* D, const float* g0, float* o, float* gT) {
    const int E = H * P, m = S / 2, W = (gate ? 2 : 1) * E + 2 * S + 3 * H + m;
    const size_t st = (size_t)H * S * P;
    const Par r{Bw, Cw, Bb, Cb, dtb, Ab, wb, D, fl, gate};
#pragma omp parallel
    {
        FTZ;
        static thread_local Buf B;
        static thread_local Core c;
        setup(B, T, H, S, P);
        c.size(T, H, P, S);
#pragma omp for schedule(static)
        for (long i = 0; i < M; i++) {
            prep(c, r, T, H, P, S, p + i * T * W);
            fwd_one(B, T, H, P, S, c.v.data(), c.k.data(), Bb, c.q.data(), Cb, c.al.data(), c.be.data(), c.ga.data(),
                    c.w.data(), c.dt.data(), g0 ? g0 + i * st : nullptr, c.y.data());
            float* O = o + i * T * E;
            for (int t = 0; t < T; t++)
                for (int h = 0; h < H; h++) {
                    const float dh = D[h];
                    const int a = t * E + h * P;
                    if (gate)
                        for (int e = a; e < a + P; e++) O[e] = (c.y[e] + dh * c.v[e]) * c.gt[e];
                    else
                        for (int e = a; e < a + P; e++) O[e] = c.y[e] + dh * c.v[e];
                }
            if (gT) memcpy(gT + i * st, B.g.data() + T * st, st * 4);
        }
    }
}
// adjoint of one sequence of the scan (adds to DV, DW, dkh, dqh; overwrites DA, DB, DG, DD)
static void bwd_one(Buf& B, int T, int H, int P, int S, const float* vv, const float* A, const float* Be,
                    const float* Ga, const float* W, const float* Dt, const float* GY, float* carry, float* dkh,
                    float* dqh, float* DV, float* DA, float* DB, float* DG, float* DW, float* DD) {
    const size_t st = (size_t)H * S * P;
    const int m = S / 2, nv = P / 16;
    const float *C = B.c.data(), *Sn = B.s.data();
    for (int t = T - 1; t >= 0; t--)
        for (int h = 0; h < H; h++) {
            const int i = t * H + h;
            const float *G0 = B.g.data() + t * st + (size_t)h * S * P,
                        *G1 = B.g.data() + (t + 1) * st + (size_t)h * S * P,
                        *U = B.u.data() + (t + 1) * st + (size_t)h * S * P, *kt = B.kh.data() + i * S,
                        *kp = t ? B.kh.data() + (i - H) * S : nullptr, *qt = B.qh.data() + i * S;
            float* ca = carry + (size_t)h * S * P;
            float *dkt = dkh + i * S, *dkp = t ? dkh + (i - H) * S : nullptr, *dqt = dqh + i * S;
            float da = 0, db = 0, dg = 0, dd = 0;
            for (int n = 0; n < nv; n++) {
                const V vt = *(const V*)(vv + i * P + 16 * n), vp = t ? *(const V*)(vv + (i - H) * P + 16 * n) : V{},
                        gyt = GY ? *(const V*)(GY + i * P + 16 * n) : V{};
                V r = {}, rp = {}, ea = {};
                for (int j = 0; j < m; j++) {
                    const size_t a = (size_t)(2 * j) * P + 16 * n, b = a + P;
                    const V Gga = *(const V*)(ca + a) + gyt * qt[2 * j],
                            Ggb = *(const V*)(ca + b) + gyt * qt[2 * j + 1];
                    dqt[2 * j] += hsum(*(const V*)(G1 + a) * gyt);
                    dqt[2 * j + 1] += hsum(*(const V*)(G1 + b) * gyt);
                    r += Gga * kt[2 * j] + Ggb * kt[2 * j + 1];
                    dkt[2 * j] += Ga[i] * hsum(Gga * vt);
                    dkt[2 * j + 1] += Ga[i] * hsum(Ggb * vt);
                    const float dth = hsum(Gga * *(const V*)(U + b) - Ggb * *(const V*)(U + a));
                    DW[t * m + j] += dth * Dt[i];
                    dd += dth * W[t * m + j];
                    const float c = C[i * m + j], s = Sn[i * m + j];
                    const V Ua = Gga * c - Ggb * s, Ub = Gga * s + Ggb * c;
                    ea += Ua * *(const V*)(G0 + a) + Ub * *(const V*)(G0 + b);
                    if (t) {
                        rp += Ua * kp[2 * j] + Ub * kp[2 * j + 1];
                        dkp[2 * j] += Be[i] * hsum(Ua * vp);
                        dkp[2 * j + 1] += Be[i] * hsum(Ub * vp);
                    }
                    *(V*)(ca + a) = A[i] * Ua;
                    *(V*)(ca + b) = A[i] * Ub;
                }
                *(V*)(DV + i * P + 16 * n) += Ga[i] * r;
                dg += hsum(r * vt);
                da += hsum(ea);
                if (t) {
                    *(V*)(DV + (i - H) * P + 16 * n) += Be[i] * rp;
                    db += hsum(rp * vp);
                }
            }
            DA[i] = da;
            DB[i] = db;
            DG[i] = dg;
            DD[i] = dd;
        }
}
extern "C" void mixer_bwd(long M, int T, int H, int P, int S, int gate, float fl, const float* p, const float* Bw,
                          const float* Cw, const float* Bb, const float* Cb, const float* dtb, const float* Ab,
                          const float* wb, const float* D, const float* g0, const float* go, const float* ggT,
                          float* dp, float* dBw, float* dCw, float* dBb, float* dCb, float* ddtb, float* dAb,
                          float* dwb, float* dD, float* dg0) {
    const int E = H * P, m = S / 2, G = gate ? E : 0, W = G + E + 2 * S + 3 * H + m;
    const size_t st = (size_t)H * S * P;
    const Par r{Bw, Cw, Bb, Cb, dtb, Ab, wb, D, fl, gate};
    const int np = 2 * S + 2 * H * S + 2 * H + m + H;
#pragma omp parallel
    {
        FTZ;
        static thread_local Buf B;
        static thread_local Core c;
        setup(B, T, H, S, P);
        c.size(T, H, P, S);
        std::vector<float> carry(st + 16), dkh(T * H * S + 16), dqh(T * H * S + 16), gy(T * E + 16);
        std::vector<double> acc(np, 0.);
        double *aBw = acc.data(), *aCw = aBw + S, *aBb = aCw + S, *aCb = aBb + H * S, *adt = aCb + H * S, *aA = adt + H,
               *aw = aA + H, *aD = aw + m;
        std::vector<float> lb(H * S), lc(H * S);
#pragma omp for schedule(static)
        for (long i0 = 0; i0 < M; i0++) {
            const float *pp = p + i0 * T * W, *go_ = go ? go + i0 * T * E : nullptr;
            float* dpp = dp + i0 * T * W;
            prep(c, r, T, H, P, S, pp);
            fwd_one(B, T, H, P, S, c.v.data(), c.k.data(), Bb, c.q.data(), Cb, c.al.data(), c.be.data(), c.ga.data(),
                    c.w.data(), c.dt.data(), g0 ? g0 + i0 * st : nullptr, c.y.data());
            if (ggT)
                memcpy(carry.data(), ggT + i0 * st, st * 4);
            else
                memset(carry.data(), 0, st * 4);
            if (go_) {
                if (gate)
                    for (int e = 0; e < T * E; e++) gy[e] = go_[e] * c.gt[e];
                else
                    memcpy(gy.data(), go_, T * E * 4);
            } else
                memset(gy.data(), 0, T * E * 4);
            memset(c.dv.data(), 0, T * E * 4);
            memset(c.dw.data(), 0, T * m * 4);
            memset(dkh.data(), 0, T * H * S * 4);
            memset(dqh.data(), 0, T * H * S * 4);
            bwd_one(B, T, H, P, S, c.v.data(), c.al.data(), c.be.data(), c.ga.data(), c.w.data(), c.dt.data(),
                    go_ ? gy.data() : nullptr, carry.data(), dkh.data(), dqh.data(), c.dv.data(), c.dal.data(),
                    c.dbe.data(), c.dga.data(), c.dw.data(), c.ddt.data());
            if (dg0) memcpy(dg0 + i0 * st, carry.data(), st * 4);
            memset(lb.data(), 0, H * S * 4);
            memset(lc.data(), 0, H * S * 4);
            for (int t = 0; t < T; t++) {
                const float *a = pp + t * W, *Bi = a + G + E, *Ci = Bi + S;
                float *q = dpp + t * W, *dx = q + G, *dB = dx + E, *dC = dB + S, *dd = dC + S, *dA = dd + H,
                      *dtr = dA + H, *dan = dtr + H;
                const float* gt_ = gy.data() + t * E;
                if (G) {
                    if (go_) {
                        const float *g1 = go_ + t * E, *y = &c.y[t * E], *v = &c.v[t * E], *dg = &c.dgt[t * E];
                        for (int h = 0; h < H; h++) {
                            const float dh = D[h];
                            for (int e = h * P; e < h * P + P; e++) q[e] = g1[e] * (y[e] + dh * v[e]) * dg[e];
                        }
                    } else
                        memset(q, 0, E * 4);
                }
                for (int h = 0; h < H; h++) {
                    const float dh = D[h];
                    float s = 0;
                    const float* v = &c.v[t * E];
                    const float* dv = &c.dv[t * E];
                    for (int e = h * P; e < h * P + P; e++) {
                        dx[e] = dv[e] + dh * gt_[e];
                        s += gt_[e] * v[e];
                    }
                    aD[h] += s;
                }
                float kb = 0, kc = 0;
                float tb[64] = {0}, tc[64] = {0};
                for (int h = 0; h < H; h++)
                    for (int s = 0; s < S; s++) {
                        const float u = dkh[(t * H + h) * S + s], w_ = dqh[(t * H + h) * S + s];
                        tb[s] += u;
                        tc[s] += w_;
                        lb[h * S + s] += u;
                        lc[h * S + s] += w_;
                    }
                for (int s = 0; s < S; s++) {
                    aBw[s] += tb[s] * Bi[s] * c.nb[t];
                    aCw[s] += tc[s] * Ci[s] * c.nc[t];
                    tb[s] *= Bw[s];
                    tc[s] *= Cw[s];
                    kb += tb[s] * Bi[s];
                    kc += tc[s] * Ci[s];
                }
                const float nb = c.nb[t], nc = c.nc[t], n3b = nb * nb * nb / S, n3c = nc * nc * nc / S;
                for (int s = 0; s < S; s++) {
                    dB[s] = tb[s] * nb - kb * n3b * Bi[s];
                    dC[s] = tc[s] * nc - kc * n3c * Ci[s];
                }
                for (int h = 0; h < H; h++) {
                    const int i = t * H + h;
                    const float dt = c.dt[i], al = c.al[i], lam = c.lam[i], Ap = c.Ap[i],
                                sp = -logf(al) / (dt > 1e-30f ? dt : 1e-30f);
                    const float gal = c.dal[i] + c.dbe[i] * dt * (1 - lam), sA = 1.f / (1.f + expf(-Ap)),
                                spA = (Ap > 0 ? Ap : 0.f) + logf(1.f + expf(-fabsf(Ap))), eff = spA > fl ? spA : fl;
                    (void)sp;
                    const float gdt = gal * al * (-eff) + c.dbe[i] * al * (1 - lam) + c.dga[i] * lam + c.ddt[i],
                                glam = -c.dbe[i] * al * dt + c.dga[i] * dt, gA = spA > fl ? gal * al * (-dt) * sA : 0.f;
                    const float raw = a[G + E + 2 * S + h] + dtb[h];
                    dd[h] = gdt / (1.f + expf(-raw));
                    dA[h] = gA;
                    dtr[h] = glam * lam * (1 - lam);
                    adt[h] += dd[h];
                    aA[h] += dA[h];
                }
                for (int j = 0; j < m; j++) {
                    const float th = c.w[t * m + j] / 3.14159265358979f;
                    dan[j] = c.dw[t * m + j] * 3.14159265358979f * (1 - th * th);
                    aw[j] += dan[j];
                }
            }
            for (int s = 0; s < H * S; s++) {
                aBb[s] += lb[s];
                aCb[s] += lc[s];
            }
        }
        // one thread after the other, always in the same order, so that the rounding does not depend on which one is first
        const int threads = omp_get_num_threads();
#pragma omp for ordered schedule(static, 1)
        for (int one = 0; one < threads; one++) {
#pragma omp ordered
            {
                for (int s = 0; s < S; s++) {
                    dBw[s] += aBw[s];
                    dCw[s] += aCw[s];
                }
                for (int s = 0; s < H * S; s++) {
                    dBb[s] += aBb[s];
                    dCb[s] += aCb[s];
                }
                for (int h = 0; h < H; h++) {
                    ddtb[h] += adt[h];
                    dAb[h] += aA[h];
                    dD[h] += aD[h];
                }
                for (int j = 0; j < m; j++) dwb[j] += aw[j];
            }
        }
    }
}
