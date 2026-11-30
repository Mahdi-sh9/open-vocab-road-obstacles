"""Write validation/test split lists, inspect label values, and make a contact sheet."""
import os
import random
import numpy as np
from PIL import Image

DATA = os.environ.get('OVD_DATA', f"/scratch/{os.environ['USER']}/oodis") + '/smiyc'
SETS = {'roadobstacle': 'RoadObstacle21', 'roadanomaly': 'RoadAnomaly21'}
os.makedirs('splits', exist_ok=True)

test_imgs = []
for short, folder in SETS.items():
    imgs = sorted(os.listdir(f'{DATA}/{folder}/images'))
    val = [f for f in imgs if f.startswith('validation')]
    test = [f for f in imgs if not f.startswith('validation')]
    for name, lst in (('val', val), ('test', test)):
        with open(f'splits/{short}_{name}.txt', 'w') as fh:
            fh.write('\n'.join(lst) + '\n')
    print(f'{folder}: {len(val)} validation, {len(test)} test')

    lab_dir = f'{DATA}/{folder}/labels_masks'
    lab = sorted(f for f in os.listdir(lab_dir) if f.endswith('labels_semantic.png'))[0]
    vals, counts = np.unique(np.array(Image.open(f'{lab_dir}/{lab}')), return_counts=True)
    print(f'  label values in {lab}: ' + ', '.join(f'{v}: {c} px' for v, c in zip(vals, counts)))
    test_imgs += [f'{DATA}/{folder}/images/{f}' for f in test]

random.seed(0)
picks = random.sample(test_imgs, 20)
W, H = 384, 216
sheet = Image.new('RGB', (5 * W, 4 * H))
for i, p in enumerate(picks):
    sheet.paste(Image.open(p).convert('RGB').resize((W, H)), ((i % 5) * W, (i // 5) * H))
out = f'{os.path.dirname(DATA)}/preview_day3.jpg'
sheet.save(out, quality=85)
print('Contact sheet:', out)
print('Pictured:', ', '.join(os.path.basename(p) for p in picks))
