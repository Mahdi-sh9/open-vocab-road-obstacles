"""Run a detector on a data split and write predictions in the OoDIS submission format.
Example:
  $PY scripts/run_detector.py --model gdino-tiny --prompt "foreground objects." --threshold 0.1 --run gdino_fg_t01
Output: $OVD_DATA/runs/<run>/<dataset>.json and config.json"""
import argparse
import json
import os
import time
import torch
from PIL import Image

DATA = os.environ['OVD_DATA']
SETS = {'roadobstacle': 'RoadObstacle21', 'roadanomaly': 'RoadAnomaly21'}
MODELS = {'gdino-tiny': 'IDEA-Research/grounding-dino-tiny'}


class GroundingDino:
    def __init__(self, name, device):
        from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
        self.processor = AutoProcessor.from_pretrained(MODELS[name])
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(MODELS[name]).to(device).eval()
        self.device = device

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


p = argparse.ArgumentParser()
p.add_argument('--model', default='gdino-tiny', choices=list(MODELS))
p.add_argument('--prompt', required=True)
p.add_argument('--threshold', type=float, default=0.1)
p.add_argument('--split', default='val', choices=['val', 'test'])
p.add_argument('--run', required=True, help='name of the output folder')
a = p.parse_args()
if a.split == 'test':
    print('WARNING: test split. Only for the final, frozen method (Day 21).')

device = 'cuda' if torch.cuda.is_available() else 'cpu'
det = GroundingDino(a.model, device)
out_dir = f'{DATA}/runs/{a.run}'
os.makedirs(out_dir, exist_ok=True)
with open(f'{out_dir}/config.json', 'w') as fh:
    json.dump(vars(a), fh, indent=1)

times = []
for short, folder in SETS.items():
    names = open(f'splits/{short}_{a.split}.txt').read().split()
    preds = []
    for fname in names:
        img = Image.open(f'{DATA}/smiyc/{folder}/images/{fname}').convert('RGB')
        t0 = time.perf_counter()
        boxes, scores = det(img, a.prompt, a.threshold)
        times.append(time.perf_counter() - t0)
        image_id = os.path.splitext(fname)[0] + '.png'   # the benchmark names every image .png
        for (x1, y1, x2, y2), s in zip(boxes, scores):
            preds.append({'image_id': image_id, 'category_id': 1, 'score': round(s, 4),
                          'bbox': [round(x1, 1), round(y1, 1), round(x2 - x1, 1), round(y2 - y1, 1)]})
    with open(f'{out_dir}/{short}.json', 'w') as fh:
        json.dump(preds, fh)
    print(f'{short}: {len(names)} images, {len(preds)} boxes')

print(f'mean time per image: {1000 * sum(times[1:]) / max(len(times) - 1, 1):.0f} ms (first image excluded)')
