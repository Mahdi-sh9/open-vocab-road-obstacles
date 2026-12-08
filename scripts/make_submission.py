"""Make submission.zip from a run: top 100 boxes per image (COCOeval uses no more),
every expected image gets at least one box (dummy box with score 0 if empty).
Usage: $PY scripts/make_submission.py RUN EXPECTED_FILES_TXT"""
import collections, json, os, sys, zipfile
DATA = os.environ['OVD_DATA']
run, expected = sys.argv[1], sys.argv[2]
want = {'fishyscapes': [], 'roadobstacle': [], 'roadanomaly': []}
for line in open(expected).read().split():
    d, name = line.split('/')
    want[d].append(name.replace('_gtCoarse_instanceIds_pred.txt', '_leftImg8bit.png').replace('_instanceIds_pred.txt', '.png'))
out = f'{DATA}/runs/{run}/submission.zip'
with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
    for d, names in want.items():
        g = collections.defaultdict(list)
        for q in json.load(open(f'{DATA}/runs/{run}/{d}.json')):
            g[q['image_id']].append(q)
        extra = set(g) - set(names)
        assert not extra, f'{d}: image ids not in the expected list, e.g. {list(extra)[:3]}'
        preds, empty = [], 0
        for n in names:
            top = sorted(g.get(n, []), key=lambda q: -q['score'])[:100]
            if not top:
                top, empty = [{'image_id': n, 'category_id': 1, 'score': 0.0, 'bbox': [0, 0, 1, 1]}], empty + 1
            preds += top
        z.writestr(f'{d}.json', json.dumps(preds))
        print(f'{d}: {len(names)} images, {len(preds)} boxes, {empty} empty images got a dummy box')
print('written', out)
