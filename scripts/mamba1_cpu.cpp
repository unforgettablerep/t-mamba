// The selective scan of Mamba-1 for the baseline S-Mamba, one fused loop with a hand-written adjoint (the official one needs CUDA):
//     x_l = exp(dt_l A) x_{l-1} + dt_l B_l u_l,   y_l = C_l x_l        u, dt, y [B][L][D],  A [S][D],  B, C [B][L][S]
#include <cmath>
#include <cstring>
#include <vector>

extern "C" void scan_fwd(long nb, int L, int D, int S, const float* u, const float* dt, const float* A, const float* B, const float* C, float* y) {
#pragma omp parallel for schedule(static)
  for (long b = 0; b < nb; b++) {
    std::vector<float> state((size_t)S * D, 0.f);
    for (int l = 0; l < L; l++) {
      long at = b * L + l;
      const float *ul = u + at * D, *tl = dt + at * D;
      float* yl = y + at * D;
      memset(yl, 0, D * sizeof(float));
      for (int s = 0; s < S; s++) {
        float bs = B[at * S + s], cs = C[at * S + s], *x = &state[(size_t)s * D];
        const float* a = A + (size_t)s * D;
#pragma omp simd
        for (int d = 0; d < D; d++) {
          x[d] = expf(tl[d] * a[d]) * x[d] + tl[d] * bs * ul[d];
          yl[d] += cs * x[d];
        }
      }
    }
  }
}

extern "C" void scan_bwd(long nb, int L, int D, int S, const float* u, const float* dt, const float* A, const float* B, const float* C,
                         const float* gy, float* gu, float* gdt, float* gA, float* gB, float* gC) {
#pragma omp parallel
  {
    std::vector<float> X((size_t)L * S * D), E((size_t)L * S * D), adjoint((size_t)S * D), own((size_t)S * D, 0.f);
#pragma omp for schedule(static)
    for (long b = 0; b < nb; b++) {
      for (int l = 0; l < L; l++) {                                      // the states and the decays of all steps
        long at = b * L + l;
        const float *ul = u + at * D, *tl = dt + at * D;
        for (int s = 0; s < S; s++) {
          size_t k = ((size_t)l * S + s) * D;
          float bs = B[at * S + s], *x = &X[k], *e = &E[k];
          const float *a = A + (size_t)s * D, *before = l ? x - (size_t)S * D : x;
#pragma omp simd
          for (int d = 0; d < D; d++) {
            e[d] = l ? expf(tl[d] * a[d]) : 0.f;
            x[d] = (l ? e[d] * before[d] : 0.f) + tl[d] * bs * ul[d];
          }
        }
      }
      std::fill(adjoint.begin(), adjoint.end(), 0.f);
      for (int l = L - 1; l >= 0; l--) {
        long at = b * L + l;
        const float *ul = u + at * D, *tl = dt + at * D, *g = gy + at * D;
        float *du = gu + at * D, *dd = gdt + at * D;
        memset(du, 0, D * sizeof(float));
        memset(dd, 0, D * sizeof(float));
        for (int s = 0; s < S; s++) {
          size_t k = ((size_t)l * S + s) * D;
          float bs = B[at * S + s], cs = C[at * S + s], sum_b = 0.f, sum_c = 0.f, *m = &adjoint[(size_t)s * D], *da = &own[(size_t)s * D];
          const float *a = A + (size_t)s * D, *x = &X[k], *e = &E[k], *before = l ? x - (size_t)S * D : x;
#pragma omp simd reduction(+ : sum_b, sum_c)
          for (int d = 0; d < D; d++) {
            float v = m[d] + g[d] * cs, w = v * e[d] * before[d];
            sum_c += g[d] * x[d];
            sum_b += v * tl[d] * ul[d];
            dd[d] += w * a[d] + v * bs * ul[d];
            da[d] += w * tl[d];
            du[d] += v * tl[d] * bs;
            m[d] = v * e[d];
          }
          gB[at * S + s] = sum_b;
          gC[at * S + s] = sum_c;
        }
      }
    }
#pragma omp critical
    for (size_t k = 0; k < own.size(); k++) gA[k] += own[k];
  }
}
