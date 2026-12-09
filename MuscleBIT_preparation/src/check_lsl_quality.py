"""Offline per-channel statistics for an LSL run (signals.csv.gz). No hardware needed.
Optionally restrict to a time window with --start/--end (seconds from the first sample)."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from check_signal_quality import statistics

def analyse(folder, start=None, end=None):
    sig = pd.read_csv(Path(folder)/'signals.csv.gz')
    t = sig['local_timestamp'].to_numpy(dtype=float)
    t = t - t[0]
    keep = np.ones(len(t), bool)
    if start is not None:
        keep &= t >= start
    if end is not None:
        keep &= t <= end
    x = sig[['A1', 'A2', 'A3', 'A4']].to_numpy(dtype=float)[keep]
    if len(x) < 2:
        raise ValueError('not enough samples in the selected window')
    rows = statistics(x, adc_min=0, adc_max=1023)
    for r in rows:
        y = x[:, r['channel']-1]
        r['boundary_fraction'] = float(np.mean((y <= 0) | (y >= 1023)))
    return dict(samples=int(len(x)), seconds=float(t[keep][-1]-t[keep][0]), channels=rows)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder')
    p.add_argument('--start', type=float)
    p.add_argument('--end', type=float)
    a = p.parse_args()
    print(json.dumps(analyse(a.folder, a.start, a.end), ensure_ascii=False, indent=2))

if __name__ == '__main__':
    main()
