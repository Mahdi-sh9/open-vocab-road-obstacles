"""Run a detector on a data split and write predictions in the OoDIS submission format.
Prompts: phrases separated by dots, e.g. "objects." or "box . animal ."
--tiles R C: also run on R x C overlapping tiles (enlarged), merge with the full image by NMS.
Output: $OVD_DATA/runs/<run>/<dataset>.json and config.json"""
import argparse
import json
import os
import time
import torch
import torchvision
from PIL import Image
from sam3_det import Sam3

DATA = os.environ['OVD_DATA']
IMAGE_DIRS = {'roadobstacle': 'smiyc/RoadObstacle21/images',
              'roadanomaly': 'smiyc/RoadAnomaly21/images',
              'fishyscapes': 'fishyscapes'}          # split entries for fishyscapes are relative paths
MODELS = {'gdino-tiny': ('gdino', 'IDEA-Research/grounding-dino-tiny'),
          'yoloe-26s': ('yoloe', 'yoloe-26s-seg.pt'),
          'yoloe-26l': ('yoloe', 'yoloe-26l-seg.pt'),
          'sam3': ('sam3', 'facebook/sam3')}


def image_id(dataset, entry):
    name = os.path.basename(entry)
    return name if dataset == 'fishyscapes' else os.path.splitext(name)[0] + '.png'


class GroundingDino:
    def __init__(self, hub_id, device, imgsz):
        from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
        self.processor = AutoProcessor.from_pretrained(hub_id)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(hub_id).to(device).eval()
        self.device = device       # imgsz unused: the processor resizes itself (short side 800)

    @torch.no_grad()
    def __call__(self, img, prompt, threshold):
        inputs = self.processor(images=img, text=prompt, return_tensors='pt').to(self.device)
        out = self.model(**inputs)
        kw = dict(target_sizes=[img.size[::-1]], text_threshold=threshold)
        try:   # newer transformers: "threshold"; older: "box_threshold"
            r = self.processor.post_process_grounded_object_detection(out, inputs.input_ids, threshold=threshold, **kw)[0]
        except TypeError:
            r = self.processor.post_process_grounded_object_detection(out, inputs.input_ids, box_threshold=threshold, **kw)[0]
        return r['boxes'].tolist(), r['scores'].tolist()


class Yoloe:
    def __init__(self, weights, device, imgsz):
        from ultralytics import YOLOE
        os.makedirs(f'{DATA}/weights', exist_ok=True)
        self.model = YOLOE(f'{DATA}/weights/{weights}')   # downloaded there on first use
        self.device = 0 if device == 'cuda' else 'cpu'
        self.imgsz, self.classes = imgsz, None

    def __call__(self, img, prompt, threshold):
        classes = [c.strip() for c in prompt.split('.') if c.strip()]
        if classes != self.classes:
            try:
                self.model.set_classes(classes)
            except TypeError:   # older Ultralytics versions need the text embeddings passed in
                self.model.set_classes(classes, self.model.get_text_pe(classes))
            self.classes = classes
        r = self.model.predict(img, conf=threshold, imgsz=self.imgsz, device=self.device, verbose=False)[0]
        return r.boxes.xyxy.cpu().tolist(), r.boxes.conf.cpu().tolist()


def tiled(det, img, prompt, threshold, rows, cols, overlap=0.2, drop_edge=False):
    """Full image plus rows x cols overlapping tiles; boxes mapped back and merged by NMS (IoU 0.5)."""
    boxes, scores = det(img, prompt, threshold)
    W, H = img.size
    tw, th = W / (cols - (cols - 1) * overlap), H / (rows - (rows - 1) * overlap)
    for r in range(rows):
        for c in range(cols):
            x0, y0 = int(c * tw * (1 - overlap)), int(r * th * (1 - overlap))
            crop = img.crop((x0, y0, int(min(W, x0 + tw)), int(min(H, y0 + th))))
            b, s = det(crop, prompt, threshold)
            cw, ch = crop.size
            for (x1, y1, x2, y2), sc in zip(b, s):
                if drop_edge and ((x0 > 0 and x1 <= 2) or (y0 > 0 and y1 <= 2) or
                                  (x0 + cw < W and x2 >= cw - 2) or (y0 + ch < H and y2 >= ch - 2)):
                    continue   # cut by an inner tile border: a piece of a larger object
                boxes.append([x1 + x0, y1 + y0, x2 + x0, y2 + y0]); scores.append(sc)
    if not boxes:
        return boxes, scores
    keep = torchvision.ops.nms(torch.tensor(boxes, dtype=torch.float), torch.tensor(scores, dtype=torch.float), 0.5).tolist()
    return [boxes[i] for i in keep], [scores[i] for i in keep]


p = argparse.ArgumentParser()
p.add_argument('--model', default='gdino-tiny', choices=list(MODELS))
p.add_argument('--prompt', required=True)
p.add_argument('--threshold', type=float, default=0.1)
p.add_argument('--imgsz', type=int, default=1280, help='input size for YOLOE')
p.add_argument('--tiles', type=int, nargs=2, default=None, metavar=('ROWS', 'COLS'))
p.add_argument('--tile-edge-drop', action='store_true', help='drop tile boxes cut by an inner tile border')
p.add_argument('--split', default='val', choices=['val', 'test'])
p.add_argument('--datasets', nargs='+', default=list(IMAGE_DIRS))
p.add_argument('--run', required=True, help='name of the output folder')
a = p.parse_args()
if a.split == 'test':
    print('WARNING: test split. Only for the final, frozen method (Day 21).')

device = 'cuda' if torch.cuda.is_available() else 'cpu'
kind, ref = MODELS[a.model]
det = {'gdino': GroundingDino, 'yoloe': Yoloe, 'sam3': Sam3}[kind](ref, device, a.imgsz)
out_dir = f'{DATA}/runs/{a.run}'
os.makedirs(out_dir, exist_ok=True)
with open(f'{out_dir}/config.json', 'w') as fh:
    json.dump(vars(a), fh, indent=1)

times = []
for dataset in a.datasets:
    split_file = f'splits/{dataset}_{a.split}.txt'
    if not os.path.exists(split_file):
        print(f'{dataset}: no {split_file}, skipped')
        continue
    entries = open(split_file).read().split()
    preds = []
    for entry in entries:
        img = Image.open(f'{DATA}/{IMAGE_DIRS[dataset]}/{entry}').convert('RGB')
        t0 = time.perf_counter()
        if a.tiles:
            boxes, scores = tiled(det, img, a.prompt, a.threshold, *a.tiles, drop_edge=a.tile_edge_drop)
        else:
            boxes, scores = det(img, a.prompt, a.threshold)
        times.append(time.perf_counter() - t0)
        for (x1, y1, x2, y2), s in zip(boxes, scores):
            preds.append({'image_id': image_id(dataset, entry), 'category_id': 1, 'score': round(s, 4),
                          'bbox': [round(x1, 1), round(y1, 1), round(x2 - x1, 1), round(y2 - y1, 1)]})
    with open(f'{out_dir}/{dataset}.json', 'w') as fh:
        json.dump(preds, fh)
    print(f'{dataset}: {len(entries)} images, {len(preds)} boxes')

print(f'mean time per image: {1000 * sum(times[1:]) / max(len(times) - 1, 1):.0f} ms (first image excluded)')
if device == 'cuda':
    print(f'peak GPU memory: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB')
