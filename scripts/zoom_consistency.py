"""Step 0b: cross-zoom consistency in the far road band.
For each box at the reference zoom (2x): is the same box (IoU >= 0.3) also found at 1x and 4x?
Consistency score = mean of its scores at 1x, 2x, 4x (0 where missing).
Compares real small objects with false alarms, and counts false alarms ranked above each real object.
Usage: $PY scripts/zoom_consistency.py"""
import collections, json, os, statistics as st, numpy as np, torch, torchvision
from PIL import Image
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection

DATA = os.environ['OVD_DATA']
HUB = 'IDEA-Research/grounding-dino-tiny'
proc = AutoProcessor.from_pretrained(HUB)
model = AutoModelForZeroShotObjectDetection.from_pretrained(HUB).cuda().eval()
ZOOMS, REF = [1, 2, 4], 2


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


def iou(x, y):
    w = max(0, min(x[2], y[2]) - max(x[0], y[0])); h = max(0, min(x[3], y[3]) - max(x[1], y[1]))
    return w * h / ((x[2] - x[0]) * (x[3] - x[1]) + (y[2] - y[0]) * (y[3] - y[1]) - w * h + 1e-9)


def at_zoom(img, z, band):
    bx1, by1, bx2, by2 = band
    W, H = img.size
    if z == 1:
        boxes, scores = detect(img)
    else:
        s = z * min(800 / H, 1333 / W)
        cw, ch = 1333 / s, 800 / s
        boxes, scores = [], []
        nx = max(1, int(np.ceil((bx2 - bx1 - cw) / (0.8 * cw))) + 1)
        ny = max(1, int(np.ceil((by2 - by1 - ch) / (0.8 * ch))) + 1)
        for i in range(ny):
            for j in range(nx):
                x0 = bx1 + j * 0.8 * cw if nx > 1 else bx1
                y0 = by1 + i * 0.8 * ch if ny > 1 else by1
                b, sc = detect(img.crop((int(x0), int(y0), int(x0 + cw), int(y0 + ch))))
                boxes += [[u[0] + int(x0), u[1] + int(y0), u[2] + int(x0), u[3] + int(y0)] for u in b]
                scores += sc
        if boxes:
            keep = torchvision.ops.nms(torch.tensor(boxes, dtype=torch.float), torch.tensor(scores), 0.5).tolist()
            boxes, scores = [boxes[k] for k in keep], [scores[k] for k in keep]
    return [(b, s) for b, s in zip(boxes, scores) if bx1 <= (b[0] + b[2]) / 2 <= bx2 and by1 <= (b[1] + b[3]) / 2 <= by2]


gt = collections.defaultdict(list)
for x in json.load(open(f'{DATA}/val_labels/fishyscapes_label.json'))['annotations']:
    X, Y, W_, H_ = x['bbox']
    if W_ * H_ < 32 ** 2:
        gt[x['image_id']].append([X, Y, X + W_, Y + H_])

conf_real, conf_fa = [], []                 # number of other zooms that confirm the box (0, 1, 2)
above_ref, above_cons, above_gate, n_obj = [], [], [], 0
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
    cols = np.where((road[int(by1 * h4 / H):max(int(by2 * h4 / H), int(by1 * h4 / H) + 1)] > 0.5).any(0))[0]
    if not len(cols):
        continue
    bx1, bx2 = cols.min() * W / w4, (cols.max() + 1) * W / w4
    pad = 0.1 * (bx2 - bx1)
    band = (int(max(0, bx1 - pad)), by1, int(min(W, bx2 + pad)), by2)
    objs = [g for g in gt[iid] if band[0] <= (g[0] + g[2]) / 2 <= band[2] and band[1] <= (g[1] + g[3]) / 2 <= band[3]]
    if not objs:
        continue
    n_obj += len(objs)
    det = {z: at_zoom(img, z, band) for z in ZOOMS}
    scored = []                              # (box, score at REF, consistency score, confirmations, is_real)
    for b, s in det[REF]:
        others, conf = [], 0
        for z in ZOOMS:
            if z == REF:
                continue
            m = [s2 for b2, s2 in det[z] if iou(b, b2) >= 0.3]
            others.append(max(m) if m else 0.0)
            conf += bool(m)
        real = any(iou(b, g) >= 0.5 for g in objs) or any(iou(b, g) >= 0.5 for g in gt[iid])
        scored.append((b, s, (s + sum(others)) / len(ZOOMS), conf, real, s if conf == 2 else 0.1 * s))
        (conf_real if real else conf_fa).append(conf)
    fas = [x for x in scored if not x[4]]
    for g in objs:
        m = [x for x in scored if iou(x[0], g) >= 0.5]
        if not m:
            continue
        best = max(m, key=lambda x: x[1])
        above_ref.append(sum(f[1] > best[1] for f in fas))
        above_cons.append(sum(f[2] > best[2] for f in fas))
        above_gate.append(sum(f[5] > best[5] for f in fas))

print(f'true small objects in the far band: {n_obj}, found at {REF}x: {len(above_ref)}')
for name, c in [('real objects', conf_real), ('false alarms', conf_fa)]:
    c = np.array(c)
    print(f'{name:13s} {len(c):6d} boxes | confirmed at 0 / 1 / 2 other zooms: '
          f'{(c == 0).mean():4.0%} / {(c == 1).mean():4.0%} / {(c == 2).mean():4.0%}')
print(f'false alarms above the real box: median {st.median(above_ref):.1f} with the {REF}x score, '
      f'{st.median(above_cons):.1f} with the consistency score '
      f'(mean {np.mean(above_ref):.1f} -> {np.mean(above_cons):.1f})')
print(f'false alarms above the real box with confirmation gate: median {st.median(above_gate):.1f} (mean {np.mean(above_gate):.1f})')
