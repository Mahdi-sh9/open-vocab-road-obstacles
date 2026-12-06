"""Ablation table with Fishyscapes results by object size.
Usage: python scripts/size_table.py NAME=RUN [NAME=RUN ...]"""
import json, os, sys
DATA = os.environ['OVD_DATA']
gt = json.load(open(f'{DATA}/val_labels/fishyscapes_label.json'))['annotations']
n = [sum(1 for a in gt if lo <= a['bbox'][2] * a['bbox'][3] < hi) for lo, hi in [(0, 32**2), (32**2, 96**2), (96**2, 1e12)]]
print(f'FS val objects: small {n[0]}, medium {n[1]}, large {n[2]}')
print(f'{"variant":18s} {"RO AP":>6s} {"RA AP":>6s} {"FS AP":>6s} {"AP_S":>6s} {"AR_S":>6s} {"AR_M":>6s} {"AR_L":>6s}')
for arg in sys.argv[1:]:
    name, run = arg.split('=')
    s = json.load(open(f'{DATA}/runs/{run}/scores.json'))
    f = s['fishyscapes']
    print(f'{name:18s} {s["roadobstacle"]["AP"]:6.1f} {s["roadanomaly"]["AP"]:6.1f} {f["AP"]:6.1f} '
          f'{f["AP_S"]:6.1f} {f["AR_S"]:6.1f} {f["AR_M"]:6.1f} {f["AR_L"]:6.1f}')
