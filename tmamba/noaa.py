"""A data set with a real lead-lag relation: hourly sea-level pressure of ten US airports, 2015 - 2018.

Weather systems travel from west to east, so every station follows its western neighbours by hours to days, and every pair
has its own delay.  Source: NOAA Global Hourly (public domain, https://registry.opendata.aws/noaa-isd/).

    python -m tmamba.noaa --out dataset/noaa_pressure.npz            # downloads about 320 MB, keeps 1.4 MB
"""
import argparse
import csv
import datetime
import io
import urllib.request

import numpy as np

URL = "https://noaa-global-hourly-pds.s3.amazonaws.com/{year}/{station}.csv"
STATIONS = {"Denver": "72565003017", "NorthPlatte": "72562024023", "Omaha": "72550014942", "DesMoines": "72546014933",
            "Chicago": "72530094846", "Detroit": "72537094847", "Cleveland": "72524014820", "Buffalo": "72528014733",
            "Albany": "72518014735", "Boston": "72509014739"}
START, END = datetime.datetime(2015, 1, 1), datetime.datetime(2019, 1, 1)


def pressure(rows, n_hours):
    """sum and number of the reports per hour (report time rounded to the nearest hour)"""
    total, count = np.zeros(n_hours), np.zeros(n_hours)
    for row in rows:
        value = row["SLP"].split(",")[0]                                 # tenths of hPa, 99999 = missing
        hour = round((datetime.datetime.fromisoformat(row["DATE"]) - START).total_seconds() / 3600)
        if value not in ("99999", "") and 0 <= hour < n_hours:
            total[hour] += int(value) / 10
            count[hour] += 1
    return total, count


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="dataset/noaa_pressure.npz")
    args = parser.parse_args()
    n_hours = int((END - START).total_seconds() // 3600)
    hours, columns = np.arange(n_hours), []
    for name, station in STATIONS.items():
        total, count = np.zeros(n_hours), np.zeros(n_hours)
        for year in range(START.year, END.year):
            with urllib.request.urlopen(URL.format(year=year, station=station), timeout=300) as f:
                parts = pressure(csv.DictReader(io.TextIOWrapper(f, "utf-8", newline="")), n_hours)
            total, count = total + parts[0], count + parts[1]
        known = count > 0
        columns.append(np.interp(hours, hours[known], total[known] / count[known]))
        print(f"{name}: {100 * (1 - known.mean()):.1f} % of the hours interpolated", flush=True)
    np.savez(args.out, data=np.stack(columns, 1).astype("float32"), names=np.array(list(STATIONS)))


if __name__ == "__main__":
    main()
