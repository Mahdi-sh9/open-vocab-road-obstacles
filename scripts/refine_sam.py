"""Box refinement with SAM: for the top-k boxes per image, segment the object in a zoomed square crop
(box prompt) and replace the box by the tight box of the mask. Scores are unchanged.
Fallback to the old box if the mask is empty or overlaps the old box with IoU < 0.3.
Fast path: own preprocessing and mask-to-box on the GPU, fp16. Prints progress.
Usage: $PY scripts/refine_sam.py IN_RUN OUT_RUN [--topk 30 --ctx 3 --min-side 64 --batch 4]"""
import argparse, collections, json, os, time, numpy as np, torch
import torch.nn.functional as F
from PIL import Image
from transformers import SamModel

DATA = os.environ['OVD_DATA']
IMAGE_DIRS = {'roadobstacle': 'smiyc/RoadObstacle21/images', 'roadanomaly': 'smiyc/RoadAnomaly21/images',
              'fishyscapes': 'fishyscapes'}
p = argparse.ArgumentParser()
p.add_argument('in_run'); p.add_argument('out_run')
p.add_argument('--topk', type=int, default=30); p.add_argument('--ctx', type=float, default=3.0)
p.add_argument('--min-side', type=float, default=64.0); p.add_argument('--hub', default='facebook/sam-vit-base')
p.add_argument('--batch', type=int, default=4)
a = p.parse_args()

S = 1024
model = SamModel.from_pretrained(a.hub).cuda().eval().half()
MEAN = torch.tensor([0.485, 0.456, 0.406], device='cuda').view(1, 3, 1, 1).half()
STD = torch.tensor([0.229, 0.224, 0.225], device='cuda').view(1, 3, 1, 1).half()


def iou_xyxy(x, y):
    w = max(0, min(x[2], y[2]) - max(x[0], y[0])); h = max(0, min(x[3], y[3]) - max(x[1], y[1]))
    return w * h / ((x[2] - x[0]) * (x[3] - x[1]) + (y[2] - y[0]) * (y[3] - y[1]) - w * h + 1e-9)


@torch.no_grad()
def masks_for(crops, boxes):
    """crops: list of PIL squares; boxes: xyxy in crop pixels. Returns tight boxes (xyxy, crop pixels) or None."""
    px = torch.from_numpy(np.stack([np.asarray(c.resize((S, S), Image.BILINEAR)) for c in crops])).cuda()
    px = (px.permute(0, 3, 1, 2).half() / 255 - MEAN) / STD
    sc = torch.tensor([S / c.size[0] for c in crops], device='cuda').view(-1, 1)
    bx = (torch.tensor(boxes, device='cuda', dtype=torch.float) * sc).view(-1, 1, 4)
    out = model(pixel_values=px, input_boxes=bx.half(), multimask_output=False)
    m = F.interpolate(out.pred_masks[:, 0].float(), size=(S, S), mode='bilinear', align_corners=False)[:, 0] > 0
    res = []
    for k, c in enumerate(crops):
        ys, xs = torch.nonzero(m[k], as_tuple=True)
        if not len(xs):
            res.append(None); continue
        f = c.size[0] / S
        res.append([xs.min().item() * f, ys.min().item() * f, (xs.max().item() + 1) * f, (ys.max().item() + 1) * f])
    return res


cfg = json.load(open(f'{DATA}/runs/{a.in_run}/config.json'))
cfg.update(refine_from=a.in_run, refine_topk=a.topk, refine_ctx=a.ctx, refine_hub=a.hub)
out_dir = f'{DATA}/runs/{a.out_run}'; os.makedirs(out_dir, exist_ok=True)
json.dump(cfg, open(f'{out_dir}/config.json', 'w'), indent=1)

for d in IMAGE_DIRS:
    src = f'{DATA}/runs/{a.in_run}/{d}.json'
    if not os.path.exists(src):
        continue
    t0 = time.time()
    preds = json.load(open(src))
    by_img = collections.defaultdict(list)
    for n, q in enumerate(preds):
        by_img[q['image_id']].append(n)
    path = {}
    for e in open(f'splits/{d}_{cfg["split"]}.txt').read().split():
        nm = os.path.basename(e)
        path[nm if d == 'fishyscapes' else os.path.splitext(nm)[0] + '.png'] = f'{DATA}/{IMAGE_DIRS[d]}/{e}'
    stats = collections.Counter()
    for done, (iid, idx) in enumerate(by_img.items(), 1):
        img = Image.open(path[iid]).convert('RGB')
        jobs = []
        for n in sorted(idx, key=lambda n: -preds[n]['score'])[:a.topk]:
            x, y, w, h = preds[n]['bbox']
            s = int(min(max(a.ctx * max(w, h), a.min_side), S))
            cx0, cy0 = int(x + w / 2 - s / 2), int(y + h / 2 - s / 2)
            jobs.append((n, img.crop((cx0, cy0, cx0 + s, cy0 + s)), [x - cx0, y - cy0, x + w - cx0, y + h - cy0], cx0, cy0))
        for i in range(0, len(jobs), a.batch):
            chunk = jobs[i:i + a.batch]
            for (n, crop, box, cx0, cy0), nb in zip(chunk, masks_for([c[1] for c in chunk], [c[2] for c in chunk])):
                if nb is None:
                    stats['kept: empty'] += 1; continue
                nb = [nb[0] + cx0, nb[1] + cy0, nb[2] + cx0, nb[3] + cy0]
                ob = [box[0] + cx0, box[1] + cy0, box[2] + cx0, box[3] + cy0]
                if iou_xyxy(nb, ob) < 0.3:
                    stats['kept: jumped'] += 1; continue
                preds[n] = dict(preds[n], bbox=[round(nb[0], 1), round(nb[1], 1), round(nb[2] - nb[0], 1), round(nb[3] - nb[1], 1)])
                stats['refined'] += 1
        if done % 25 == 0:
            print(f'  {d}: {done}/{len(by_img)} images, {time.time() - t0:.0f} s', flush=True)
    json.dump(preds, open(f'{out_dir}/{d}.json', 'w'))
    print(f'{d}: {dict(stats)} | {time.time() - t0:.0f} s', flush=True)
