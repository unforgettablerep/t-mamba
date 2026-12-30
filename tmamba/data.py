"""The usual long-term forecasting benchmarks as standardized float32 arrays [T, N] with their usual splits.

The only time information is the clock: the number of time steps since the first row.  Time of day and day of week follow
from it, so files without a date column work as well.  With a date column the clock follows the time stamps (weather.csv
repeats one row and then misses nine, so its row numbers are not a clock).

    python -m tmamba.data --data_dir dataset             lists the data sets that are found
    python -m tmamba.data --data_dir dataset --convert   writes a copy NAME.npz of each of them that loads much faster
"""
import argparse
import csv
import datetime
import gzip
import os

import numpy as np
import torch

# name: (accepted file names, steps per day)
FILES = {
    "ETTh1": (("ETTh1.csv",), 24),
    "ETTh2": (("ETTh2.csv",), 24),
    "ETTm1": (("ETTm1.csv",), 96),
    "ETTm2": (("ETTm2.csv",), 96),
    "Weather": (("weather.csv",), 144),
    "Exchange": (("exchange_rate.csv", "exchange_rate.txt", "exchange_rate.txt.gz"), 1),
    "ECL": (("electricity.csv", "electricity.txt", "electricity.txt.gz"), 24),
    "Traffic": (("traffic.csv", "traffic.txt", "traffic.txt.gz"), 24),
    "Solar": (("solar_AL.txt", "solar_AL.txt.gz", "solar_AL.csv"), 144),
    "PEMS03": (("PEMS03.npz", "pems03.npz"), 288),
    "PEMS04": (("PEMS04.npz", "pems04.npz"), 288),
    "PEMS07": (("PEMS07.npz", "pems07.npz"), 288),
    "PEMS08": (("PEMS08.npz", "pems08.npz"), 288),
    "NOAA": (("noaa_pressure.npz",), 24),                                # python -m tmamba.noaa
}


def parse_date(text):
    for form in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y/%m/%d %H:%M:%S", "%Y/%m/%d %H:%M", "%Y-%m-%d", "%Y/%m/%d"):
        try:
            return datetime.datetime.strptime(text, form)
        except ValueError:
            pass
    raise ValueError(f"unknown date format: {text}")


def find(name, root):
    """path of the file of a data set anywhere below `root`, the fast copy first"""
    for known in (f"{name}.npz", *FILES[name][0]):
        for folder, _, files in sorted(os.walk(root, followlinks=True)):
            if known in files:
                return os.path.join(folder, known)
    raise FileNotFoundError(f"none of {FILES[name][0]} below {root}")


def read(path, day_len):
    """x [T, N] float64 and clock [T] from .npz (PEMS, NOAA, fast copies), .csv with a header and a date column, or plain .txt"""
    if path.endswith(".npz"):
        with np.load(path) as z:
            x, clock = z["data"], z["clock"] if "clock" in z else None
        return (x[:, :, 0] if x.ndim == 3 else x).astype("float64"), np.arange(len(x)) if clock is None else clock
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", newline="", encoding="latin1") as f:
        rows = list(csv.reader(f))
    if ".txt" in path:
        x = np.array([[float(v) for v in row] for row in rows if row])
        return x, np.arange(len(x))
    dates = [parse_date(row[0]) for row in rows[1:]]
    clock = np.array([round((d - dates[0]).total_seconds() * day_len / 86400) for d in dates])
    if day_len == 1:                                                     # trading days: count rows, not calendar days
        clock = np.arange(len(dates))
    return np.array([[float(v or 0) for v in row[1:]] for row in rows[1:]]), clock


def splits(name, n):
    """end of train / validation / test, and whether the first validation (test) window may look back into the split
    before it"""
    if name.startswith("ETT"):
        month = 30 * FILES[name][1]
        return 12 * month, 16 * month, 20 * month, True
    if name.startswith("PEMS"):
        return int(0.6 * n), int(0.8 * n), n, False
    return int(0.7 * n), n - int(0.2 * n), n, True


class Series:
    """Windows of a series that is standardized with its training part.

    x [T, N], clock [T], ends: the ends of the training, validation and test part, overlap: the first validation (test)
    window may look back into the part before it"""

    def __init__(self, x, clock, day_len, seq_len, pred_len, ends, overlap=True):
        train, val, test = ends
        x = np.asarray(x, "float64")[:test]
        std = x[:train].std(0)
        x = (x - x[:train].mean(0)) / np.where(std == 0, 1, std)
        self.day_len, self.seq_len, self.pred_len = day_len, seq_len, pred_len
        self.x, self.n_train, self.n_vars = torch.from_numpy(x.astype("float32")), train, x.shape[1]
        back = seq_len if overlap else 0
        size = seq_len + pred_len
        self.starts = {part: np.arange(a, b - size + 1)
                       for part, a, b in (("train", 0, train), ("val", train - back, val), ("test", val - back, test))}
        self.windows = self.x.unfold(0, size, 1)                         # a view: no copies of the series are made
        self.clock = torch.as_tensor(np.asarray(clock)[:test])

    def batch(self, starts, device="cpu"):
        """-> window [B, L, N], horizon [B, H, N], clock of the first step [B]"""
        starts = torch.as_tensor(starts)
        w = self.windows[starts].transpose(1, 2).to(device)
        return w[:, : self.seq_len], w[:, self.seq_len:], self.clock[starts].to(device)


def load(name, root, seq_len, pred_len):
    """-> Series of a benchmark whose file is anywhere below `root`"""
    x, clock = read(find(name, root), FILES[name][1])
    *ends, overlap = splits(name, len(x))
    return Series(x, clock, FILES[name][1], seq_len, pred_len, ends, overlap)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data_dir", default="dataset")
    parser.add_argument("--convert", action="store_true")
    args = parser.parse_args()
    for name, (_, day_len) in FILES.items():
        try:
            path = find(name, args.data_dir)
        except FileNotFoundError:
            print(f"{name:9s} not found")
            continue
        x, clock = read(path, day_len)
        train, val, test, _ = splits(name, len(x))
        print(f"{name:9s} {x.shape[1]:4d} variates, {x.shape[0]:6d} steps, {day_len:4d} per day, train / validation / test "
              f"{train} / {val - train} / {test - val}   {path}")
        fast = os.path.join(args.data_dir, f"{name}.npz")
        if args.convert and not os.path.exists(fast):
            np.savez_compressed(fast, data=x, clock=clock)


if __name__ == "__main__":
    main()
