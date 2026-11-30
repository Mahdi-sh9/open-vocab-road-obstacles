"""Two checks of the scoring pipeline: perfect boxes (AP should be 100)
and one whole-image box per image (AP should be close to 0)."""
import json
import os

DATA = os.environ.get('OVD_DATA', f"/scratch/{os.environ['USER']}/oodis")
for name in ('sanity_perfect', 'sanity_whole_image'):
    os.makedirs(f'{DATA}/runs/{name}', exist_ok=True)
for d in ('roadobstacle', 'roadanomaly'):
    gt = json.load(open(f'{DATA}/val_labels/{d}_label.json'))
    perfect = [{'image_id': a['image_id'], 'bbox': a['bbox'], 'category_id': 1, 'score': 1.0}
               for a in gt['annotations']]
    whole = [{'image_id': im['id'], 'bbox': [0, 0, im['width'], im['height']], 'category_id': 1, 'score': 0.5}
             for im in gt['images']]
    json.dump(perfect, open(f'{DATA}/runs/sanity_perfect/{d}.json', 'w'))
    json.dump(whole, open(f'{DATA}/runs/sanity_whole_image/{d}.json', 'w'))
print('Sanity predictions written to', f'{DATA}/runs')
