"""Step 0 go/no-go: does zooming into the far road band raise true small objects above the false alarms?
Far band = rows from horizon - 3% to horizon + 20% of the image height, columns = road width there (+10%).
Zoom z: the band is tiled with crops that Grounding DINO processes at z times the full-image scale.
Per true small object (< 32x32 px) inside the band and per zoom: found?, score, false alarms above it.
Usage: $PY scripts/zoom_probe.py [--zooms 1 2 4 6]"""
import argparse, collections, json, os, statistics as st, numpy as np, torch, torchvision
from PIL import Image
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection

DATA = os.environ['OVD_DATA']
p = argparse.ArgumentParser(); p.add_argument('--zooms', type=float, nargs='+', default=[1, 2, 4, 6]); a = p.parse_args()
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
    return r['boxes'].tolist(), r['scores'].tolist()


def iou(x, y):   # x, y as [x1, y1, x2, y2]
    w = max(0, min(x[2], y[2]) - max(x[0], y[0])); h = max(0, min(x[3], y[3]) - max(x[1], y[1]))
    return w * h / ((x[2] - x[0]) * (x[3] - x[1]) + (y[2] - y[0]) * (y[3] - y[1]) - w * h + 1e-9)


gt = collections.defaultdict(list)
for x in json.load(open(f'{DATA}/val_labels/fishyscapes_label.json'))['annotations']:
    X, Y, W_, H_ = x['bbox']
    if W_ * H_ < 32 ** 2:
        gt[x['image_id']].append([X, Y, X + W_, Y + H_])

res = {z: [] for z in a.zooms}       # per zoom: (found, score, false alarms above)
fa_per_img = {z: [] for z in a.zooms}
n_in_band = 0
for e in open('splits/fishyscapes_val.txt').read().split():
    iid = os.path.basename(e)
    if iid not in gt:
        continue
    img = Image.open(f'{DATA}/fishyscapes/{e}').convert('RGB')
    W, H = img.size
    road = np.load(f'{DATA}/road/fishyscapes/{os.path.splitext(iid)[0]}.npz')['road'].astype(np.float32)
    h4, w4 = road.shape
    rows = np.where((road[:, w4 // 4: 3 * w4 // 4] > 0.5).mean(1) > 0.02)[0]
    if not len(rows):
        continue
    hz = rows.min() * H / h4
    by1, by2 = max(0, int(hz - 0.03 * H)), min(H, int(hz + 0.20 * H))
    band_road = road[int(by1 * h4 / H):max(int(by2 * h4 / H), int(by1 * h4 / H) + 1)] > 0.5
    cols = np.where(band_road.any(0))[0]
    if not len(cols):
        continue
    bx1, bx2 = cols.min() * W / w4, (cols.max() + 1) * W / w4
    pad = 0.1 * (bx2 - bx1)
    bx1, bx2 = int(max(0, bx1 - pad)), int(min(W, bx2 + pad))
    objs = [g for g in gt[iid] if bx1 <= (g[0] + g[2]) / 2 <= bx2 and by1 <= (g[1] + g[3]) / 2 <= by2]
    if not objs:
        continue
    n_in_band += len(objs)
    s_full = min(800 / H, 1333 / W)              # scale Grounding DINO uses for the full image
    for z in a.zooms:
        if z == 1:
            boxes, scores = detect(img)
        else:
            s = z * s_full
            cw, ch = 1333 / s, 800 / s                # crop size that Grounding DINO processes at scale s
            boxes, scores = [], []
            nx = max(1, int(np.ceil((bx2 - bx1 - cw) / (0.8 * cw))) + 1)
            ny = max(1, int(np.ceil((by2 - by1 - ch) / (0.8 * ch))) + 1)
            for i in range(ny):
                for j in range(nx):
                    x0 = bx1 + j * 0.8 * cw if nx > 1 else bx1
                    y0 = by1 + i * 0.8 * ch if ny > 1 else by1
                    crop = img.crop((int(x0), int(y0), int(x0 + cw), int(y0 + ch)))
                    b, sc = detect(crop)
                    boxes += [[u[0] + int(x0), u[1] + int(y0), u[2] + int(x0), u[3] + int(y0)] for u in b]
                    scores += sc
            if boxes:
                keep = torchvision.ops.nms(torch.tensor(boxes, dtype=torch.float), torch.tensor(scores), 0.5).tolist()
                boxes, scores = [boxes[k] for k in keep], [scores[k] for k in keep]
        inband = [(b, s) for b, s in zip(boxes, scores) if bx1 <= (b[0] + b[2]) / 2 <= bx2 and by1 <= (b[1] + b[3]) / 2 <= by2]
        fa = [s for b, s in inband if all(iou(b, g) < 0.5 for g in gt[iid])]
        fa_per_img[z].append(len(fa))
        for g in objs:
            m = [s for b, s in inband if iou(b, g) >= 0.5]
            if m:
                res[z].append((True, max(m), sum(f > max(m) for f in fa)))
            else:
                res[z].append((False, 0.0, None))

print(f'true small objects inside the far band: {n_in_band}')
for z in a.zooms:
    found = [r for r in res[z] if r[0]]
    above = [r[2] for r in found]
    print(f'zoom {z:>3}: found {len(found):3d}/{len(res[z])} | median score {st.median([r[1] for r in found]) if found else 0:.3f}'
          f' | median false alarms above {st.median(above) if above else 0:5.1f} | mean false alarms in band per image {np.mean(fa_per_img[z]):6.1f}')
