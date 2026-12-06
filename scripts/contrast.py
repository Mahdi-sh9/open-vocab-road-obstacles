"""E2: zoomed second look. For each box, DINOv2 patch features on a zoomed square crop around it.
contrast = (most unusual patch inside the box vs road patches around it) - (typical road-vs-road difference).
Road patches come from the SegFormer road maps (road_maps.py).
Usage: $PY scripts/contrast.py RUN [--ctx 5 --min-side 56 --size 224]
Output: $OVD_DATA/contrast/<run>/<dataset>.json  (one value per box in run order; null = too little road around)"""
import argparse, collections, json, os, time, numpy as np, torch
from PIL import Image
from transformers import AutoModel

DATA = os.environ['OVD_DATA']
IMAGE_DIRS = {'roadobstacle': 'smiyc/RoadObstacle21/images', 'roadanomaly': 'smiyc/RoadAnomaly21/images',
              'fishyscapes': 'fishyscapes'}
p = argparse.ArgumentParser()
p.add_argument('run')
p.add_argument('--ctx', type=float, default=5.0, help='crop side = ctx * longer box side')
p.add_argument('--min-side', type=float, default=56.0, help='minimum crop side in pixels')
p.add_argument('--size', type=int, default=224)
a = p.parse_args()

model = AutoModel.from_pretrained('facebook/dinov2-base').cuda().eval().half()
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).cuda().half()
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).cuda().half()
G = a.size // 14


def contrasts(img, road, boxes):
    W, H = img.size
    h4, w4 = road.shape
    crops, metas, out = [], [], []
    for x, y, w, h in boxes:
        side = max(a.ctx * max(w, h), a.min_side)
        x0, y0 = int(x + w / 2 - side / 2), int(y + h / 2 - side / 2)
        s = int(side)
        crops.append(img.crop((x0, y0, x0 + s, y0 + s)).resize((a.size, a.size), Image.BILINEAR))
        metas.append((x0, y0, s, x, y, w, h))
    jj, ii = np.meshgrid(np.arange(G), np.arange(G))          # row-major, like the ViT patch tokens
    for i in range(0, len(crops), 128):
        batch = torch.from_numpy(np.stack([np.asarray(c) for c in crops[i:i + 128]])).cuda().half().permute(0, 3, 1, 2) / 255
        with torch.no_grad():
            f = model(pixel_values=(batch - MEAN) / STD).last_hidden_state[:, 1:, :]
        f = torch.nn.functional.normalize(f.float(), dim=-1).cpu().numpy()
        for k, feats in enumerate(f):
            x0, y0, s, x, y, w, h = metas[i + k]
            step = s / G
            px0, py0 = x0 + jj * step, y0 + ii * step
            inside = (px0 < x + w) & (px0 + step > x) & (py0 < y + h) & (py0 + step > y)
            cx, cy = px0 + step / 2, py0 + step / 2
            valid = (cx >= 0) & (cx < W) & (cy >= 0) & (cy < H)
            rp = road[np.clip((cy * h4 / H).astype(int), 0, h4 - 1), np.clip((cx * w4 / W).astype(int), 0, w4 - 1)]
            ref = (~inside & valid & (rp >= 0.5)).ravel()
            inside = inside.ravel()
            if ref.sum() < 8 or inside.sum() == 0:
                out.append(None)
                continue
            R, B = feats[ref], feats[inside]
            anom_b = 1 - (B @ R.T).max(1)
            rr = R @ R.T
            np.fill_diagonal(rr, -1)
            anom_r = 1 - rr.max(1)
            out.append(float(anom_b.max() - np.median(anom_r)))
    return out


cfg = json.load(open(f'{DATA}/runs/{a.run}/config.json'))
os.makedirs(f'{DATA}/contrast/{a.run}', exist_ok=True)
for d in IMAGE_DIRS:
    src = f'{DATA}/runs/{a.run}/{d}.json'
    if not os.path.exists(src):
        continue
    t0 = time.time()
    preds = json.load(open(src))
    by_img = collections.defaultdict(list)
    for n, q in enumerate(preds):
        by_img[q['image_id']].append(n)
    result = [None] * len(preds)
    for e in open(f'splits/{d}_{cfg["split"]}.txt').read().split():
        name = os.path.basename(e)
        iid = name if d == 'fishyscapes' else os.path.splitext(name)[0] + '.png'
        if iid not in by_img:
            continue
        img = Image.open(f'{DATA}/{IMAGE_DIRS[d]}/{e}').convert('RGB')
        road = np.load(f'{DATA}/road/{d}/{os.path.splitext(name)[0]}.npz')['road'].astype(np.float32)
        if max(img.size) > 2048:          # road maps were made on images limited to 2048 px
            img.thumbnail((2048, 2048))
            sc = img.size[0] / Image.open(f'{DATA}/{IMAGE_DIRS[d]}/{e}').size[0]
        else:
            sc = 1.0
        idx = by_img[iid]
        vals = contrasts(img, road, [[v * sc for v in preds[n]['bbox']] for n in idx])
        for n, v in zip(idx, vals):
            result[n] = v
    json.dump(result, open(f'{DATA}/contrast/{a.run}/{d}.json', 'w'))
    ok = [v for v in result if v is not None]
    print(f'{d}: {len(preds)} boxes, {len(ok)} with road context, {time.time() - t0:.0f} s')
