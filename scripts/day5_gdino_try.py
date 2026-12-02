"""Day 5: Grounding DINO (Swin-T) on 3 validation images; saves pictures with boxes."""
import glob
import os
import time
import torch
from PIL import Image, ImageDraw
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection

DATA = os.environ['OVD_DATA']
MODEL = 'IDEA-Research/grounding-dino-tiny'
PROMPT = 'foreground objects.'   # lower case, ending with a dot, as Grounding DINO expects
THRESHOLD = 0.1                  # as in Ilyas et al. on RoadObstacle21
STEMS = [f'{DATA}/smiyc/RoadObstacle21/images/validation_10',
         f'{DATA}/smiyc/RoadObstacle21/images/validation_11',
         f'{DATA}/smiyc/RoadAnomaly21/images/validation0000']

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print('device:', device, torch.cuda.get_device_name(0) if device == 'cuda' else '')
processor = AutoProcessor.from_pretrained(MODEL)
model = AutoModelForZeroShotObjectDetection.from_pretrained(MODEL).to(device).eval()
os.makedirs(f'{DATA}/vis', exist_ok=True)

for stem in STEMS:
    path = glob.glob(stem + '.*')[0]
    img = Image.open(path).convert('RGB')
    inputs = processor(images=img, text=PROMPT, return_tensors='pt').to(device)
    t0 = time.perf_counter()
    with torch.no_grad():
        out = model(**inputs)
    if device == 'cuda':
        torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000
    kw = dict(target_sizes=[img.size[::-1]], text_threshold=THRESHOLD)
    try:   # newer transformers call it "threshold", older ones "box_threshold"
        res = processor.post_process_grounded_object_detection(out, inputs.input_ids, threshold=THRESHOLD, **kw)[0]
    except TypeError:
        res = processor.post_process_grounded_object_detection(out, inputs.input_ids, box_threshold=THRESHOLD, **kw)[0]

    draw = ImageDraw.Draw(img)
    for box, score in zip(res['boxes'].tolist(), res['scores'].tolist()):
        draw.rectangle(box, outline=(255, 0, 0), width=3)
        draw.text((box[0], max(0, box[1] - 12)), f'{score:.2f}', fill=(255, 0, 0))
    name = os.path.splitext(os.path.basename(path))[0]
    img.save(f'{DATA}/vis/day5_gdino_{name}.jpg', quality=85)
    scores = sorted(res['scores'].tolist(), reverse=True)
    print(f'{name}: {len(scores)} boxes, top scores {[round(s, 2) for s in scores[:5]]}, {ms:.0f} ms')

if device == 'cuda':
    print(f'peak GPU memory: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB')
