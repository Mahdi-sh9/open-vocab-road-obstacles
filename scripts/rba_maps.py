"""Cache RbA anomaly maps (Mask2Former Swin-B, Cityscapes + COCO outliers) at half resolution.
RbA score = -sum_k tanh(logit_k): high where no known Cityscapes class claims the pixel.
Run with $RBA_PY.  Usage: $RBA_PY scripts/rba_maps.py --split val
Output: $OVD_DATA/rba/<dataset>/<image stem>.npz with array 'rba' (float16, higher = more anomalous)"""
import argparse, os, sys, time, numpy as np, torch
from PIL import Image

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA, RBA = os.environ['OVD_DATA'], os.environ['RBA_DIR']
sys.path.insert(0, RBA)
from easydict import EasyDict as edict
from train_net import Trainer, setup
from detectron2.checkpoint import DetectionCheckpointer

IMAGE_DIRS = {'roadobstacle': 'smiyc/RoadObstacle21/images', 'roadanomaly': 'smiyc/RoadAnomaly21/images',
              'fishyscapes': 'fishyscapes'}
p = argparse.ArgumentParser()
p.add_argument('--split', default='val')
p.add_argument('--model', default='swin_b_1dl_rba_ood_coco')
a = p.parse_args()

cwd = os.getcwd(); os.chdir(RBA)
cfg = setup(edict({'config_file': f'ckpts/{a.model}/config.yaml', 'eval-only': True, 'opts': ['OUTPUT_DIR', '/tmp/rba_out']}))
model = Trainer.build_model(cfg)
DetectionCheckpointer(model).resume_or_load(f'ckpts/{a.model}/model_final.pth', resume=False)
model.cuda().eval()
os.chdir(cwd)

for d in IMAGE_DIRS:
    os.makedirs(f'{DATA}/rba/{d}', exist_ok=True)
    entries = open(f'{REPO}/splits/{d}_{a.split}.txt').read().split()
    t0 = time.time()
    for k, e in enumerate(entries):
        img = Image.open(f'{DATA}/{IMAGE_DIRS[d]}/{e}').convert('RGB')
        if max(img.size) > 2048:
            img.thumbnail((2048, 2048))
        x = torch.from_numpy(np.asarray(img).copy()).permute(2, 0, 1).float()
        with torch.no_grad():
            logits = model([{'image': x.cuda()}])[0]['sem_seg']
        score = -logits.tanh().sum(0)
        score = torch.nn.functional.avg_pool2d(score[None, None], 2)[0, 0]
        s = score.cpu().numpy()
        np.savez_compressed(f'{DATA}/rba/{d}/{os.path.splitext(os.path.basename(e))[0]}.npz', rba=s.astype(np.float16))
        if k == 0:
            v = (s - s.min()) / (s.max() - s.min() + 1e-9)
            Image.fromarray((v * 255).astype(np.uint8)).save(f'{REPO}/vis/rba_{d}.png')
    print(f'{d}: {len(entries)} maps, {1000 * (time.time() - t0) / len(entries):.0f} ms/image | check vis/rba_{d}.png', flush=True)
