"""Cache per-pixel road probability and MSP anomaly (1 - max softmax) from SegFormer-B2 trained on Cityscapes.
Usage: $PY scripts/road_maps.py [--split val]
Output: $OVD_DATA/road/<dataset>/<image stem>.npz with arrays road, anom (float16, 1/4 resolution)"""
import argparse, os, numpy as np, torch
from PIL import Image
from transformers import SegformerImageProcessor, SegformerForSemanticSegmentation

DATA = os.environ['OVD_DATA']
IMAGE_DIRS = {'roadobstacle': 'smiyc/RoadObstacle21/images', 'roadanomaly': 'smiyc/RoadAnomaly21/images',
              'fishyscapes': 'fishyscapes'}
HUB = 'nvidia/segformer-b2-finetuned-cityscapes-1024-1024'
p = argparse.ArgumentParser(); p.add_argument('--split', default='val'); a = p.parse_args()

proc = SegformerImageProcessor.from_pretrained(HUB, do_resize=False)
model = SegformerForSemanticSegmentation.from_pretrained(HUB).cuda().eval()
road_id = model.config.label2id['road']
for d in IMAGE_DIRS:
    os.makedirs(f'{DATA}/road/{d}', exist_ok=True)
    entries = open(f'splits/{d}_{a.split}.txt').read().split()
    means = []
    for e in entries:
        img = Image.open(f'{DATA}/{IMAGE_DIRS[d]}/{e}').convert('RGB')
        if max(img.size) > 2048:                       # very large web images: limit GPU memory
            img.thumbnail((2048, 2048))
        with torch.no_grad():
            x = proc(images=img, return_tensors='pt')['pixel_values'].cuda()
            prob = model(pixel_values=x).logits.softmax(1)[0]
        road = prob[road_id].cpu().numpy().astype(np.float16)
        anom = (1 - prob.max(0).values).cpu().numpy().astype(np.float16)
        name = os.path.basename(e)
        stem = os.path.splitext(name)[0]
        np.savez_compressed(f'{DATA}/road/{d}/{stem}.npz', road=road, anom=anom)
        means.append(float(road.mean()))
        if e == entries[0]:
            os.makedirs('vis', exist_ok=True)
            Image.fromarray((road.astype(np.float32) * 255).astype(np.uint8)).save(f'vis/road_{d}.png')
    print(f'{d}: {len(entries)} maps, mean road share {np.mean(means):.2f} | check vis/road_{d}.png')
