"""Print a compact score table. Usage: python scripts/table.py RUN [RUN ...]"""
import json, os, sys
DATA = os.environ['OVD_DATA']
print(f'{"run":20s} {"prompt":36s} {"RO AP":>6s} {"RA AP":>6s} {"FS AP":>6s} {"FS AR":>6s}')
for r in sys.argv[1:]:
    s = json.load(open(f'{DATA}/runs/{r}/scores.json'))
    c = json.load(open(f'{DATA}/runs/{r}/config.json'))
    g = lambda d, k: s.get(d, {}).get(k, float('nan'))
    print(f'{r:20s} {c["prompt"][:36]:36s} {g("roadobstacle","AP"):6.1f} {g("roadanomaly","AP"):6.1f} '
          f'{g("fishyscapes","AP"):6.1f} {g("fishyscapes","AR100"):6.1f}')
