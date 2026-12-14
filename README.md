# Training-Free Detection of Unknown Road Obstacles

Detect **unknown objects on the road** (lost cargo, animals, debris) as bounding boxes, **without training anything**.
The method combines frozen, publicly available models: two open-vocabulary detectors, a road segmenter trained on
Cityscapes, and SAM. It is evaluated on the [OoDIS anomaly detection benchmark](https://vision.rwth-aachen.de/oodis)
(RoadObstacle21, RoadAnomaly21, Fishyscapes Lost & Found) and runs on a single NVIDIA T4 (16 GB).

**Test result (OoDIS detection, CodaLab):** 42.24 Unified AP, 3rd place on the public leaderboard,
+6.0 AP over the published open-vocabulary baseline, without any training.

---

## Method

```
image ──► Grounding DINO-T  ("objects.", 2x2 tiles + full image) ─┐
      └─► YOLOE-26s         ("objects.", 2x2 tiles + full image) ─┤
                                                                   ▼
        drop tile boxes cut by inner tile borders (tile edge fix)
                                                                   ▼
        road support: score x mean P(road) in a strip below/beside the box
        (SegFormer-B2, Cityscapes), applied to each detector's raw scores
                                                                   ▼
        rank-normalised score fusion of both detectors (IoU 0.5, weight 0.95 on Grounding DINO)
                                                                   ▼
        v3 only: box refinement, mean of the detector box and the SAM ViT-H box (+0.5 px)
```

Design principles that came out of the experiments:

* **Evidence must enter before rank fusion.** Fused scores are uniform ranks; any re-scoring applied after fusion
  reorders the top of the list and collapses AP.
* **Road support is the strongest single signal.** It fixes most false alarms on normal objects (parked cars,
  buildings) that both detectors agree on.
* **Tiling with an edge fix** finds small, distant obstacles; tile boxes cut by a tile border are pieces of larger objects.

## Results

### Test (OoDIS detection leaderboard, AP@[0.5:0.95])

| Version | Unified | Fishyscapes | RoadAnomaly21 | RoadObstacle21 |
|---|---|---|---|---|
| Open-vocabulary baseline (Ilyas et al., 2024) | – | 22.7 | 22.7 | 48.3 |
| **v1** (frozen before test) | **41.96** | 35.56 | 16.71 | 52.37 |
| v2 (fusion weight 0.99) | 41.90 | 33.37 | 21.20 | 52.61 |
| **v3** (+ SAM ViT-H box refinement) | **42.24** | – | – | – |

v2 and v3 were submitted after v1 and are reported as separate submissions. Per-dataset v3 scores: see the leaderboard entry (mahdi_sh9).
The Unified score weights the datasets roughly as 0.52 RO + 0.35 FS + 0.13 RA (solved from published entries).

### Validation (enlarged, see below)

| Version | RO (263 img) | RA (38 img) | FS (100 img) |
|---|---|---|---|
| Grounding DINO "foreground objects." (paper setup) | 48.3 | 37.7 | 12.2 |
| v1 | 68.2 | 34.6 | 42.3 |
| v3 | 69.7 | 34.7 | 43.4 |

Paired bootstrap (200 resamples): v3 minus v1 = +0.7 to +2.2 AP (RO), +0.6 to +1.7 AP (FS).

## Key findings

1. **Finding obstacles is largely solved; box precision is the bottleneck.** On the enlarged RoadObstacle
   validation set, 99-100% of all obstacles are found and the top-100 boxes are 100% correct, yet AP50 is 88
   while AP is 68. With perfect boxes for the found objects, AP would rise by +19.8 (RO), +13.5 (RA), +11.5 (FS).
   SAM-B, SAM-H, box voting and zoom re-detection all recover only about +1 AP, consistent with ~1 px label
   uncertainty at mask edges for objects of ~10 px.
2. **Small official validation sets mislead.** RO21 (30 images) and RA21 (10 images) validation predicted
   the wrong direction for several decisions. Enlarged with deduplicated public data, they predicted the test
   results correctly (e.g. the paper setup scores exactly 48.3 on enlarged RO val and on RO test).
3. **Negative results** (all measured, see `log.md`): known-object removal with RF-DETR (helps one detector,
   redundant once fused), size filter (hurts RoadAnomaly), ego-vehicle band filter, DINOv2 patch contrast,
   perspective plausibility, detector agreement for fusion weights, RbA anomaly evidence, cross-zoom
   consistency, 2x3 tiles (+0.7, below the decision rule).

## Validation data

Decisions were made on validation data only, with rules fixed before each experiment.

* **Fishyscapes:** 100 official validation images with instance labels.
  *Note:* these 100 images are also part of the Fishyscapes test set (4.5% of it).
* **RoadObstacle:** 30 official images + 233 frames of
  [Street Obstacle Sequences](https://zenodo.org/records/7144906) (every 40th video frame, `scripts/add_sos.py`).
* **RoadAnomaly:** 10 official images + 28 images of
  [Road Anomaly 2019](https://www.epfl.ch/labs/cvlab/data/road-anomaly) that are **not** in RoadAnomaly21
  (32 exact duplicates removed with a perceptual hash, `scripts/add_ra19.py`).

## Reproduce

```bash
source scripts/env.sh            # paths: OVD_DATA, OVD_ENV, HF_HOME; GPU selection
bash scripts/setup_env.sh        # Python env (torch, transformers, ultralytics, pycocotools, numpy<2)
bash scripts/download_data.sh    # RoadAnomaly21 / RoadObstacle21 from Hugging Face
# Fishyscapes Lost & Found images + labels: see comments in download_data.sh

# validation
python scripts/make_val_gt.py && python scripts/make_fs_val_gt.py
python scripts/run_detector.py --model gdino-tiny --prompt "objects." --threshold 0.02 \
       --tiles 2 2 --tile-edge-drop --run val_gdino
python scripts/run_detector.py --model yoloe-26s --prompt "objects." --threshold 0.001 --imgsz 1280 \
       --tiles 2 2 --tile-edge-drop --run val_yoloe
python scripts/road_maps.py --split val
python scripts/road_rescore.py val_gdino val_gdino_rb1 --mode b --beta 1
python scripts/road_rescore.py val_yoloe val_yoloe_rb1 --mode b --beta 1
python scripts/fuse.py val_gdino_rb1 val_yoloe_rb1 val_v1 --w 0.95
python scripts/evaluate.py $OVD_DATA/runs/val_v1 $OVD_DATA/val_labels

# test submission (v1, then v3)
bash scripts/run_test.sh          # detectors, road support, fusion -> runs/test_final
bash scripts/run_test_v3.sh       # SAM ViT-H refinement -> submission_test_v3.zip
```

Git tags `freeze-v1`, `freeze-v2`, `freeze-v3` mark the exact code of each submitted version.

## Repository layout

| Path | Content |
|---|---|
| `scripts/run_detector.py` | Grounding DINO / YOLOE / SAM 3 with prompts, tiling and the tile edge fix |
| `scripts/road_maps.py`, `road_rescore.py` | SegFormer road maps and road support |
| `scripts/fuse.py` | rank-normalised fusion of two detector runs |
| `scripts/refine_sam.py`, `box_adjust.py` | SAM box refinement (v3) |
| `scripts/evaluate.py`, `bootstrap.py`, `size_table.py` | COCO evaluation (same settings as the OoDIS scorer), bootstrap ranges |
| `scripts/error_analysis.py`, `oracle_boxes.py`, `compare_boxes.py` | error analysis and localisation ceiling |
| `scripts/add_sos.py`, `add_ra19.py` | validation set enlargement |
| `results/` | scores and configs of every run; `results/test/` submission records |
| `log.md` | full research log: every experiment, rule and result, including negative ones |

## Acknowledgements

Built on [Grounding DINO](https://github.com/IDEA-Research/GroundingDINO),
[YOLOE](https://docs.ultralytics.com), [SegFormer](https://huggingface.co/nvidia/segformer-b2-finetuned-cityscapes-1024-1024),
[Segment Anything](https://segment-anything.com) and the
[OoDIS benchmark suite](https://github.com/kumuji/anomaly-benchmark-suite).
Comparison: Ilyas, Freeman, Rottmann, *On the Potential of Open-Vocabulary Models for Object Detection in
Unusual Street Scenes* (ECCV 2024 Workshops).

## License

MIT, see `LICENSE`. The datasets and pretrained models keep their own licenses.

Author: Mahdi Shafiei Dehnavi, TU Clausthal
