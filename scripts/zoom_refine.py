"""Zoom re-detection: for the top-k boxes per image, re-run Grounding DINO on a crop of ctx x the box
(it is enlarged to ~800 px inside the model, so small objects get many more pixels) and take the detection
that best overlaps the old box. Guards: IoU(new, old) >= 0.5 and the new box must not touch the crop edge.
Writes OUT_replace (new box), OUT_mean (old+new)/2 and, with --sam RUN, OUT_mean3 (old+new+SAM)/3. Scores unchanged.
Usage: $PY scripts/zoom_refine.py IN_RUN OUT --dataset D [--topk 10 --ctx 2 --min-side 48 --sam RUN]"""
import argparse, collections, json, os, time, numpy as np, torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection

DATA = os.environ['OVD_DATA']
IMAGE_DIRS = {'roadobstacle': 'smiyc/RoadObstacle21/images', 'roadanomaly': 'smiyc/RoadAnomaly21/images',
              'fishyscapes': 'fishyscapes'}
p = argparse.ArgumentParser()
p.add_argument('in_run'); p.add_argument('out'); p.add_argument('--dataset', required=True)
p.add_argument('--topk', type=int, default=10); p.add_argument('--ctx', type=float, default=2.0)
p.add_argument('--min-side', type=float, default=48.0); p.add_argument('--sam', default=None)
a = p.parse_args()
HUB = 'IDEA-Research/grounding-dino-tiny'
proc = AutoProcessor.from_pretrained(HUB)
model = AutoModelForZeroShotObjectDetection.from_pretrained(HUB).cuda().eval()


@torch.no_grad()
def detect(img):
    inputs = proc(images=img, text='objects.', return_tensors='pt').to('cuda')
    out = model(**inputs)
    kw = dict(target_sizes=[img.size[::-1]], text_threshold=0.02)
    try:
        r = proc.post_process_grounded_object_detection(out, inputs.input_ids, threshold=0.02, **kw)[0]
    except TypeError:
        r = proc.post_process_grounded_object_detection(out, inputs.input_ids, box_threshold=0.02, **kw)[0]
    return r['boxes'].tolist()


def iou(x, y):   # xyxy
    w = max(0, min(x[2], y[2]) - max(x[0], y[0])); h = max(0, min(x[3], y[3]) - max(x[1], y[1]))
    return w * h / ((x[2] - x[0]) * (x[3] - x[1]) + (y[2] - y[0]) * (y[3] - y[1]) - w * h + 1e-9)


d = a.dataset
cfg = json.load(open(f'{DATA}/runs/{a.in_run}/config.json'))
preds = json.load(open(f'{DATA}/runs/{a.in_run}/{d}.json'))
sam = json.load(open(f'{DATA}/runs/{a.sam}/{d}.json')) if a.sam else None
path = {}
for e in open(f'splits/{d}_{cfg["split"]}.txt').read().split():
    nm = os.path.basename(e)
    path[nm if d == 'fishyscapes' else os.path.splitext(nm)[0] + '.png'] = f'{DATA}/{IMAGE_DIRS[d]}/{e}'
by_img = collections.defaultdict(list)
for n, q in enumerate(preds):
    by_img[q['image_id']].append(n)

new = {}
stats, t0 = collections.Counter(), time.time()
for done, (iid, idx) in enumerate(by_img.items(), 1):
    img = Image.open(path[iid]).convert('RGB')
    for n in sorted(idx, key=lambda n: -preds[n]['score'])[:a.topk]:
        x, y, w, h = preds[n]['bbox']
        sw, sh = max(a.ctx * w, a.min_side), max(a.ctx * h, a.min_side)
        cx0, cy0 = int(round(x + w / 2 - sw / 2)), int(round(y + h / 2 - sh / 2))
        cw, ch = int(round(sw)), int(round(sh))
        old = [x - cx0, y - cy0, x + w - cx0, y + h - cy0]
        cands = detect(img.crop((cx0, cy0, cx0 + cw, cy0 + ch)))
        best = max(cands, key=lambda b: iou(b, old), default=None)
        if best is None or iou(best, old) < 0.5:
            stats['kept: no match'] += 1; continue
        if best[0] <= 1 or best[1] <= 1 or best[2] >= cw - 1 or best[3] >= ch - 1:
            stats['kept: touches crop edge'] += 1; continue
        new[n] = [best[0] + cx0, best[1] + cy0, best[2] + cx0, best[3] + cy0]
        stats['refined'] += 1
    if done % 25 == 0:
        print(f'  {d}: {done}/{len(by_img)} images, {time.time() - t0:.0f} s', flush=True)


def write(name, combine):
    out = []
    for n, q in enumerate(preds):
        if n in new:
            x, y, w, h = q['bbox']
            boxes = [[x, y, x + w, y + h], new[n]]
            if sam is not None:
                sx, sy, sw_, sh_ = sam[n]['bbox']; boxes.append([sx, sy, sx + sw_, sy + sh_])
            b = combine(np.array(boxes, float))
            q = dict(q, bbox=[round(float(b[0]), 2), round(float(b[1]), 2), round(float(b[2] - b[0]), 2), round(float(b[3] - b[1]), 2)])
        out.append(q)
    os.makedirs(f'{DATA}/runs/{name}', exist_ok=True)
    json.dump(dict(cfg, zoom_refine=vars(a)), open(f'{DATA}/runs/{name}/config.json', 'w'), indent=1)
    json.dump(out, open(f'{DATA}/runs/{name}/{d}.json', 'w'))


write(f'{a.out}_replace', lambda B: B[1])
write(f'{a.out}_mean', lambda B: B[:2].mean(0))
if sam is not None:
    write(f'{a.out}_mean3', lambda B: B.mean(0))
print(f'{d}: {dict(stats)} | {time.time() - t0:.0f} s', flush=True)
