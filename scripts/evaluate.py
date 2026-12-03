"""Score detections with the same COCOeval settings as the OoDIS detection scorer.
Usage: python scripts/evaluate.py RUN_DIR LABEL_DIR [dataset ...]
RUN_DIR holds <dataset>.json prediction lists; results go to RUN_DIR/scores.json."""
import json
import sys
from pathlib import Path
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

KEYS = ['AP', 'AP50', 'AP75', 'AP_S', 'AP_M', 'AP_L', 'AR1', 'AR10', 'AR100', 'AR_S', 'AR_M', 'AR_L']
run_dir, label_dir = Path(sys.argv[1]), Path(sys.argv[2])
datasets = sys.argv[3:] or ['roadobstacle', 'roadanomaly', 'fishyscapes']

results = {}
for d in datasets:
    gt = COCO(str(label_dir / f'{d}_label.json'))
    ids = set(gt.getImgIds())
    preds = [p for p in json.load(open(run_dir / f'{d}.json')) if p['image_id'] in ids]
    if not preds:
        print(f'{d}: no predictions for these images')
        continue
    ev = COCOeval(gt, gt.loadRes(preds), 'bbox')
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    results[d] = {k: round(float(v) * 100, 2) for k, v in zip(KEYS, ev.stats)}

print(json.dumps(results, indent=1))
with open(run_dir / 'scores.json', 'w') as fh:
    json.dump(results, fh, indent=1)
