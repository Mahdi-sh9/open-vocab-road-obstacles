"""Build/check the test split files from the benchmark's expected list.
Usage: $PY scripts/make_test_splits.py EXPECTED_FILES_TXT"""
import glob, os, sys
DATA = os.environ['OVD_DATA']
want = {'fishyscapes': [], 'roadobstacle': [], 'roadanomaly': []}
for line in open(sys.argv[1]).read().split():
    d, name = line.split('/')
    want[d].append(name.replace('_gtCoarse_instanceIds_pred.txt', '_leftImg8bit.png').replace('_instanceIds_pred.txt', '.png'))
index = {os.path.basename(p): os.path.relpath(p, f'{DATA}/fishyscapes')
         for p in glob.glob(f'{DATA}/fishyscapes/leftImg8bit/*/*/*_leftImg8bit.png')}
fs = want['fishyscapes']
missing = [n for n in fs if n not in index]
open('splits/fishyscapes_test.txt', 'w').write('\n'.join(index[n] for n in fs if n in index) + '\n')
val = {os.path.basename(x) for x in open('splits/fishyscapes_val.txt').read().split()}
print(f'fishyscapes: expected {len(fs)}, found {len(fs) - len(missing)}, missing {len(missing)} | val images inside test: {len(val & set(fs))}')
for d in ['roadobstacle', 'roadanomaly']:
    have = {os.path.splitext(x)[0] + '.png' for x in open(f'splits/{d}_test.txt').read().split()}
    w = set(want[d])
    print(f'{d}: expected {len(w)}, in our split {len(have)}, missing {len(w - have)}, extra {len(have - w)}')
