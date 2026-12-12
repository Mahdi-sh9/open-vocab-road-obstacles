# Research log

## Day 1
Read the OoDIS paper and the benchmark-suite README. Created this repository.
## Day 2
Read Ilyas, Freeman & Rottmann (ECCV 2024 W). Summarised their models, prompts and results in results/prior_work.md.
Key point: Grounding DINO with the prompt "foreground objects" reaches 0.483 AP on RoadObstacle21. That is the number to beat.
## Day 3
Downloaded RoadObstacle21 (30 val / 412 test) and RoadAnomaly21 (10 val / 100 test).
Labels are pixel masks only for the validation images.
RoadObstacle21: small objects on the road (sled, toy motorbike, small dark items), often far away;
fog, snow, low sun glare, night. RoadAnomaly21: large animals (horses, bear, boar, sheep).
Design notes: small objects are the main challenge; glare/snow edges/night likely false alarms;
known-object removal must use Cityscapes classes only, because COCO animals are anomalies here.
## Day 4
Validation labels from masks: RoadObstacle21 30 images / 45 boxes, RoadAnomaly21 10 images / 16 boxes.
Scorer = COCO bbox evaluation as in the official OoDIS script (pycocotools 2.0.7, numpy<2).
Sanity checks: perfect boxes AP 100; whole-image boxes AP ~0. Pipeline works.
Finding: the public OoDIS detection scorer only scores Fishyscapes L&F; asked the organizers.
Submission image ids end in .png; every test image needs at least one box.
Email sent to the organizers (rules on foundation models, scored datasets, validation labels).
## Day 5
Installed torch + transformers in the ovd env; T4 works.
Grounding DINO Tiny (IDEA-Research/grounding-dino-tiny), prompt "foreground objects.", threshold 0.1:
~510 ms per image, 2.08 GB GPU memory. On validation_10 it finds the 3 small obstacles,
plus one huge box covering most of the image (false alarm; candidate fix: maximum box size).## Day 5
Installed torch + transformers in the ovd env; T4 works.
Grounding DINO Tiny (IDEA-Research/grounding-dino-tiny), prompt "foreground objects.", threshold 0.1:
~510 ms per image, 2.08 GB GPU memory. On validation_10 it finds the 3 small obstacles,
plus one huge box covering most of the image (false alarm; candidate fix: maximum box size).
## Day 6
Run script + Grounding DINO Tiny, "foreground objects.", threshold 0.1, ~547 ms/image.
Validation AP: RoadObstacle21 71.0 (AP50 93.8), RoadAnomaly21 91.5 (AP50 100).
Much higher than Ilyas et al. on test (48.3 / 19.5) with the same setup:
our validation sets are tiny (30 / 10 images) and easier than test.
Decision: add the Fishyscapes L&F validation set (100 images, instance labels) before tuning.
## Day 6b
Added Fishyscapes L&F validation: 100 images with OoDIS instance labels (class 26xxx = anomaly).
Grounding DINO Tiny, "foreground objects.", 0.1: Fishyscapes AP 11.9, AP50 15.8, AR100 43.2
(Ilyas et al.: 22.7 with prompt "objects"). Fishyscapes = main validation set from now on.
## Day 7 (3 Dec): YOLOE-26 baselines
- Prompt "foreground objects.", imgsz 1280. At threshold 0.1 YOLOE scores near 0 AP: its scores for an abstract prompt are tiny.
- YOLOE-26l at 0.001: RO 29.8 / RA 25.2 / FS 10.5 AP (GDINO-T at 0.1: 71.0 / 91.5 / 11.9). About 75 ms and 0.4 GB vs 533 ms and 2.1 GB.
- To do on Day 9: test GDINO at lower thresholds too, for a fair comparison.- YOLOE-26s at 0.001: RO 41.5 / RA 20.3 / FS 16.3 AP (AR100 FS 40.5). Best on Fishyscapes so far; check on Day 9 that it holds after tuning thresholds.

## Day 8a (3 Dec): Grounding DINO threshold check (SAM 3 access pending)
- GDINO-T on FS: AP 11.9 / 12.1 / 12.2 at thresholds 0.1 / 0.05 / 0.02; AR100 43 -> 51.
- Lower thresholds raise recall but not AP: GDINO finds the obstacles but ranks them below false alarms.
- False alarms seen in vis/: parked cars and bus, the ego car's hood star (every L&F frame), huge boxes.
- Week 3 plan: known-object removal (RF-DETR, Cityscapes classes), ego-car filter, max box-size filter. All tuned on val only.
- YOLOE-26s (16.3 FS AP) stays the best Fishyscapes baseline so far.

## Day 8 (3 Dec): SAM 3 baseline
- SAM 3, "foreground objects.", threshold 0.05: RO 25.6 / RA 54.9 / FS 7.9 AP, FS AR100 46.5. 1945 ms/image, 5.0 GB on T4.
- Same pattern as GDINO: high recall, poor ranking. Too slow to be the main detector.
- Conclusion of baselines: the contribution should be removing and re-ranking false alarms, not a new detector. Main candidate: GDINO-T (best recall).

## Day 9 (4 Dec): prompt study (6 prompts, GDINO-T at 0.02, YOLOE-26s at 0.001)
- Rule set before results: best FS AP wins, must beat "foreground objects." by > 1 AP.
- Winner for both: "objects."  GDINO FS 12.2 -> 15.7; YOLOE-26s FS 16.3 -> 26.6. Same as Ilyas et al. on FS.
- On RO/RA "objects." is a bit worse (YOLOE RA 20 -> 10), but those sets are tiny: one prompt for all datasets.
- Specific prompts ("obstacle.", "object on the road.") are much worse. Table: results/val/day9/table.txt
- New best baseline: YOLOE-26s + "objects." (26.6 FS AP, ~75 ms/image).

## Day 10 (4 Dec): checkpoint, results table v1 -> results/table_v1.md
- All baselines run on the T4 (max 5 GB, SAM 3). Best FS: YOLOE-26s 26.6. Best recall and RO/RA: GDINO-T.
- Week 3: filters (known objects, ego car, box size) on both YOLOE-26s and GDINO-T.

## Day 11 (4 Dec, unfinished): known-object removal
- Separate env for RF-DETR: /scratch/$USER/envs/rfdetr ($RF_PY in env.sh).
- New scripts: known_objects.py (RF-DETR known boxes -> $OVD_DATA/known/), filter_known.py (hard/soft removal).
- Class list moved to rfdetr.assets.coco_classes (fixed, not yet tested).
- NEXT: run known_objects.py, check that "car" is the most common class, then step 5 (settings sweep + table).

## Day 11 (6 Dec): known-object removal (RF-DETR, Cityscapes classes, kconf 0.5)
- Class check OK: FS top class car; RO top classes dog/cat (anomalies, kept).
- GDINO-T "objects.": FS 15.7 -> 26.2 AP with soft removal (score * (1 - covered)). Core idea works.
- YOLOE-26s: no gain (26.6 -> 26.1); its false alarms are not mainly cars.
- IoU instead of "covered": no gain (25.8). Negative result, kept "covered".
- RA21 drops 87.9 -> 76.5 for GDINO (10 images): RF-DETR may call some anomalies truck/person. Check in Week 4.
- Chosen: soft + covered. Table: results/val/day11/table.txt

## Day 11 (6 Dec): known-object removal (RF-DETR, Cityscapes classes, kconf 0.5)
- Class check OK: FS top class car; RO top classes dog/cat (anomalies, kept).
- GDINO-T "objects.": FS 15.7 -> 26.2 AP with soft removal (score * (1 - covered)). Core idea works.
- YOLOE-26s: no gain (26.6 -> 26.1); its false alarms are not mainly cars.
- IoU instead of "covered": no gain (25.8). Negative result, kept "covered".
- RA21 drops 87.9 -> 76.5 for GDINO (10 images): RF-DETR may call some anomalies truck/person. Check in Week 4.
- Chosen: soft + covered. Table: results/val/day11/table.txt

## Day 12 (6 Dec): geometric filters
- Hotspots (box_hotspots.py): ego hood star at centre x 0.55-0.60, y 0.80-0.85, in 97/100 FS images for GDINO; wide hood boxes at the bottom.
- Size filter: FS up (GDINO 26.2 -> 28.9 at max-area 0.02) but RA21 collapses 76.5 -> 35.5 (large anomalies). Rejected: it fits L&F's small objects, not a general method.
- Ego filter, star region 0.52,0.77,0.63,0.88 (FS camera only): GDINO 26.2 -> 28.4, recall and RO/RA unchanged. Kept.
- Ego band (y > 0.77) loses recall (56.6 -> 55.5): some obstacles are close to the car. Rejected.
- Method so far: GDINO-T "objects." -> known removal (soft) -> ego star = 28.4 FS AP (start: 15.7).

## Day 13 (6 Dec): score fusion GDINO + YOLOE-26s (fuse.py: rank-normalised, IoU 0.5 matching)
- FS AP: w 0.3/0.5/0.7/0.8/0.9 = 28.9/32.5/34.0/34.5/34.8. Plateau 0.7-0.9. Chosen w = 0.9.
- Method so far: 12.2 (paper setup) -> 15.7 (prompt) -> 26.2 (known removal) -> 28.4 (ego) -> 34.8 (fusion).
- Problem: fusion lowers RO21 67.8 -> 58.7 and RA21 76.5 -> 45.6 (YOLOE weak there).
- Options for Day 20: (a) fusion for all datasets, (b) per dataset chosen on val (fusion for FS only). Depends on which datasets the leaderboard scores (open question to organizers).

## Day 14 (6 Dec): tiling for small objects (2x2 tiles + full image, NMS 0.5)
- pipeline.sh reproduces Day 13 (28.4 / 34.8): OK.
- Tiles on both models: FS 34.8 -> 40.5 AP, recall 57 -> 65; RO 58.7 -> 66.5; RA 45.6 -> 18.6 (large anomalies cut into pieces).
- Time: GDINO 2742 ms + YOLOE 210 ms per image (+ RF-DETR). Offline only.
- Next: drop tile boxes cut by inner tile borders (fix for RA).

## Day 14 (6 Dec): tiling for small objects (2x2 tiles + full image, NMS 0.5)
- pipeline.sh reproduces Day 13 (28.4 / 34.8): OK.
- Tiles on both models: FS 34.8 -> 40.5 AP, recall 57 -> 65; RO 58.7 -> 66.5; RA 45.6 -> 18.6 (large anomalies cut into pieces).
- Time: GDINO 2742 ms + YOLOE 210 ms per image (+ RF-DETR). Offline only.
- Next: drop tile boxes cut by inner tile borders (fix for RA).
- Edge fix (--tile-edge-drop: drop tile boxes touching an inner tile border):
  fused FS 40.5 -> 43.2, RA 18.6 -> 28.9, RO 68.2. GDINO path alone: RO 70.9 / RA 70.4 / FS 29.5.
- RA damage now comes from fusion, not tiling. Day 20 option: fused for FS, GDINO path for RO/RA.
- Best so far (FS val): tiles 2x2 + edge fix -> known removal -> ego star -> fusion w 0.9 = 43.2 AP.

## Day 15 (6 Dec): checkpoint 3 passed. results/table_v2.md
- Method 43.2 FS AP vs best baseline 26.6 (YOLOE-26s) and paper setup 12.2.
- Small objects: AP 22.0 -> 34.8, recall 41 -> 55. Still the largest gap (45% never found).
- Large-object recall dropped 93.8 -> 77.5: find the step in the Week 4 ablation.
- Images with 0/N found (top 5): 13_Elly_Beinhorn_Str_000003_000140, 01_Hanns_Klemm_Str_45_000008_000060, 01_Hanns_Klemm_Str_45_000003_000090.

## Day 16 (6 Dec): ablation (results/val/ablation_day16.txt)
- Removing a step from the full method (FS AP 43.2): fusion -13.7, tiling -8.4, edge fix -2.7, ego -0.8, known removal +-0.
- Known removal is redundant once fusion is used (YOLOE rarely boxes cars), and it caused the large-object recall loss: AR_L 77.5 -> 96.2 without it, RA 28.9 -> 35.5.
- Rule set before the result: freeze the simplest version if within 1 AP. simple = 42.5 -> chosen.
- CHOSEN METHOD: 2x2 tiles + edge fix (GDINO-T 0.02 and YOLOE-26s 0.001, prompt "objects.") -> rank-normalised fusion w 0.9.
- Negative results for the report: known-object removal (helps a single detector, +10.5, redundant with fusion), IoU-based removal, size filter (hurts RA), ego band.
- Still open: fusion lowers RA21 (GDINO path 70.4 vs fused 35.5). Decide on Day 20.

## Day 17 (6 Dec): robustness (results/val/day17/robustness.txt)
- w 0.7/0.8/0.9 = 42.4/42.8/42.5 FS AP (plateau); w 0.95 = 40.8. Fusion IoU 0.3/0.5/0.7 within 0.6 AP.
- Tiles 2x3: 43.7 FS but RO 68.2 -> 58.5, 3.7 s/image. Bootstrap difference -0.3 to +3.2: not proven. Keep 2x2.
- Bootstrap: method FS AP 35.2-50.4; gain over start +20.9 to +31.0 (real); full vs simple -1.6 to +2.6 (equal).
- Report AP with bootstrap ranges: 100 images give about +-7 AP uncertainty.
- GDINO with tiles alone (no fusion): RO 70.9 / RA 80.6 / FS 24.6. Paper setup (GDINO "foreground objects.", no tiles): RO 71.0 / RA 91.5 / FS 12.2.

## Day 19 (6 Dec): E7 agreement signal (results/val/day19/agreement.txt), label-free
- Agreement GDINO <-> YOLOE (tiles) is the same on all datasets: 0.62-0.68 (top5/top20); YOLOE confirmed by GDINO 0.76 RA vs 0.81 FS (top10/top50).
- Negative: agreement does not detect the RA21 failure. Both models box normal objects (people, cars, buildings); fusion pushes these up. Consistency is not correctness.
- Decision: stop problem 2 (E8/BoS only if time). Move to problem 1: E3 (soft road gating with SegFormer Cityscapes), then E2.

## Day 20 (6 Dec): E3 road support (SegFormer-B2 Cityscapes), results/val/day20/road_table.txt
- Rule: keep if FS AP +1 and RO/RA not down more than 5.
- GDINO tiles + road (score * mean P(road) below/beside box): RO 70.9 -> 82.4, RA 80.6 -> 75.9, FS 24.6 -> 35.4. Kept.
- Road on top of fusion: FS 42.5 -> 40.4 (no gain). Mode c (x MSP inside box): fails, the segmenter calls small obstacles road.
- Road on both models, then fusion w 0.95: RO 76.3 / RA 64.7 / FS 42.3 (fusion alone: 68.2 / 35.5 / 42.5). RA recovers without a per-dataset choice.
- NEW METHOD: 2x2 tiles + edge fix (GDINO-T, YOLOE-26s) -> road support on both -> rank fusion w 0.95.
- Small objects still ranked low (median global rank 687 vs 445 for fusion alone). Problem 1 remains: next E2.

## Day 21 (6 Dec): E2 zoomed DINOv2 contrast vs road patches (contrast.py), negative
- No NaN (checked). Real objects get LOWER contrast than false alarms (median 0.44 vs 0.58): max-over-patches grows with box size.
- Within size classes the direction is right but weak: tiny 0.354 vs 0.295, small 0.470 vs 0.446, larger 0.493 vs 0.610 (reversed).
- Rescoring all boxes: FS 42.3 -> 2.9 (b 0.5). Only small boxes, within size class: FS 42.3 -> 23.7; small median rank 687 -> 560.
- Lesson: fused scores are densely packed, so a weak extra factor reorders a lot. Only strong signals help (road support did).
- E2 stopped. Method unchanged: tiles + edge fix -> road support on both -> fusion w 0.95.

## Paper v2, Step 0 (7 Dec): zoom probe (zoom_probe.py), far band = horizon -3% .. +20% of height, road width
- 101 of 103 small FS val objects lie in the far band.
- zoom 1/2/4/6: found 73/90/91/96 of 101; median score 0.12/0.23/0.32/0.31; false alarms above the true box 14/7/7/13; false alarms per band 98/140/378/1041.
- GO, with a limit: zoom helps up to ~2x (half the false alarms above), beyond 4x false alarms explode.
- Next: Step 0b cross-zoom consistency; Step 1 band zoom 2-3x vs 2x2 tiles at equal runtime.

## Paper v2, Step 0b (7 Dec): cross-zoom consistency (zoom_consistency.py), negative
- Boxes at 2x confirmed at both 1x and 4x: real objects 90%, false alarms 54%.
- Mean score over zooms: false alarms above the real box 7 -> 10.5 (worse: tiny objects score low at 1x).
- Gate (x0.1 if not confirmed at both): median 7 -> 6, mean 16.1 -> 18.4. No real gain.
- The false alarms that outrank real objects are the strong, persistent ones (gravel, marks); consistency does not separate them.
- Remaining: Step 1, band zoom vs 2x2 tiles at equal runtime.

## Test result (8 Dec 2026), single submission of freeze-v1
- Unified AP 41.96 | Fishyscapes 35.56 | RoadAnomaly21 16.71 | RoadObstacle21 52.37 (AP50 56.8 unified).
- Leaderboard: rank 3 of 5 visible (danielbogdoll 49.24: FS 41.3 / RA 27.8 / RO 59.8; sadiailyas 47.05).
- Leaderboard "Unified" combines all three datasets (answers the open question; public script is outdated).
- vs Ilyas et al. 2024 (GDINO, test): FS +12.9, RO +4.1, RA -6.0.
- Val vs test: FS 42.3 -> 35.6 (inside bootstrap range 35.2-50.4); RO 76.3 -> 52.4; RA 64.7 -> 16.7 (10 val images misled us).
- Biggest gap: RA21 (web images, YOLOE + fusion push up normal objects). Next: small objects (FS AP_S 26.0).

## Paper v2 (8 Dec): RbA box evidence (Swin-B, Cityscapes + COCO outliers; rba_maps.py, rba_box.py, rba_rescore.py)
- Setup: own env; detectron2 built without CUDA (CUDA_VISIBLE_DEVICES="" during build); MSDeformAttn PyTorch fallback. 0.9 s/image on T4.
- Box statistic: q90 saturates at 0 (useless on FS). mean / frac (share of pixels with RbA > -0.1) separate well: AUROC RO 0.78-0.96, RA 0.64-0.70, FS 0.67-0.83.
- Rescoring AFTER fusion collapses AP (FS 42.3 -> 2-25): fused scores are uniform ranks, so any factor reorders the top. Same cause as E2.
- Lesson: evidence must enter BEFORE rank fusion, on raw detector scores (as road support does).
- Before fusion (frac, b 0.5): RO 75.1 / RA 62.1 / FS 42.4, sum -3.7. Rejected: overlaps with road support.
- Problem: RA21 val (10 images, 64.7) does not reflect RA21 test (16.7). Next: larger RA-like validation set (Road Anomaly 2019, ~60 images).

## (8 Dec) RA validation enlarged + version 2
- Road Anomaly 2019: 60 images, 32 exact duplicates of RA21 removed (dHash distance 0), 28 added -> RA val 38 images, 164 boxes (add_ra19.py). Backup of old files: *_ra21only.
- New RA val is representative: method 34.6 < paper setup 37.7 (same order as on test: 16.7 < 22.7). Old 10-image val showed the opposite.
- RbA on RA(38): GDINO+road 40.0 -> 39.4, method 34.6 -> 33.6. RbA rejected.
- Fusion weight (sum RO+RA38+FS): w 0.95 153.1 | 0.97 156.6 | 0.99 158.5 | 1.0 157.8.
- VERSION 2 (freeze-v2): same as freeze-v1 but fusion w 0.99. Val: RO 80.6 / RA(38) 38.6 / FS 39.3.

## Test v2 (8 Dec): Unified 41.90 (v1 41.96) | FS 33.37 | RA 21.20 | RO 52.61
- RA +4.5 (predicted +4.0 by the enlarged RA val: it works). FS -2.2 (predicted -3.0). RO +0.2 (predicted +4.3: RO val of 30 images is unrepresentative).
- Unified weights, solved from 3 entries: about 0.52 RO + 0.35 FS + 0.13 RA. RO dominates the leaderboard.
- Keep v1 as main leaderboard entry. Next: a larger RO-like validation set (no overlap with test).

## (9 Dec) RO validation enlarged with SOS (Street Obstacle Sequences, Zenodo 7144906)
- Every 5th labeled frame: 233 frames, 309 boxes (add_sos.py; instance_ood within semantic_ood == 254). RO val: 263 images. Backups *_ro21only.
- Representative: paper setup scores 48.3 on RO(263) = paper's RO21 test number 48.3 (old 30-image val: 71.0).
- Weighted val score (0.52 RO + 0.35 FS + 0.13 RA): w 0.95/0.97/0.99/1.0 = 54.8/55.0/54.7/53.2. Flat, as on test (v1 41.96, v2 41.90). w question closed; v1 stays.
- Next: re-check decisions made on the old 30 RO images (2x3 tiles, prompt, threshold) on RO(263).

## (9 Dec) Re-check 2x3 tiles on enlarged val (run_val_t23.sh)
- Weighted (0.52 RO + 0.35 FS + 0.13 RA): 2x2 54.8 vs 2x3 55.5 (+0.7 < 1.0 rule). Rejected, v1 stays. 2x3 is ~30% slower.
- RO(263): 68.2 vs 68.2. The Day 17 "RO -10 with 2x3" was an artefact of the 30-image RO val.
- FS: 42.3 -> 44.1, AP_S 33.3 -> 37.7. Option for small-object focus (report in paper).

## (11 Dec) Localisation analysis and SAM box refinement
- RO(263) error analysis (error_analysis.py): 99-100% of objects found, top-100 precision 100%. Loss is box precision: RO AP50 88 vs AP 68.
- Ceiling with perfect boxes for found objects (oracle_boxes.py): RO +19.8, RA +13.5, FS +11.5 (weighted about +16).
- SAM ViT-B refinement (refine_sam.py, top 30 boxes, 3x crop): RO 62.0, FS 37.3, weighted 49.7 (v1 54.8). Worse.
- compare_boxes.py: SAM boxes 1-2 px too small on all sides (threshold of upsampled mask); old boxes have IoU 0.82-0.90 and no bias (old +-1 px both worse).
- box_adjust.py: best = mean(old, SAM) + 0.5 px: weighted 55.4 (+0.6 < 1 rule). Rejected.
- Running: SAM ViT-H (run_samh.sh). If < +1 again: stop box refinement.
- Box voting (box_vote.py; average with best-matching boxes from GDINO/YOLOE 2x2 and 2x3 runs, IoU 0.5/0.7):
  weighted 54.4-54.6 (v1 54.8). No gain: sources share the same systematic, resolution-limited edge errors.
  Only a higher-resolution view can help: zoom re-detection (next) or SAM ViT-H.

## (11 Dec) SAM ViT-H box refinement -> VERSION 3 (freeze-v3)
- Val: H mean(old, SAM-H) + 0.5 px: RO 69.7 / RA 34.7 / FS 43.4, weighted 55.9 (v1 54.8, +1.1).
- Paired bootstrap vs v1: RO +0.7 to +2.2, FS +0.6 to +1.7 (both above 0: real, small gain).
- VERSION 3 = v1 + refine_sam.py (facebook/sam-vit-huge, top 30 boxes, 3x crop, max 1024) + box_adjust.py mean with old box, k 0.5.

## (12 Dec) Zoom re-detection (zoom_refine.py, GDINO on 2x crop of top-10 boxes, guards: IoU >= 0.5, not touching crop edge)
- Weighted: replace 54.9 | mean(old, zoom) 55.5 | mean3(old, zoom, SAM-H) 55.1 | mean3 + 0.5 px 55.8. v3 = 55.9. Not adopted.
- SAM-B, SAM-H, box voting and zoom re-detection all reach about +1 at most, far below the oracle ceiling (+16).
- Likely cause: label uncertainty (~1 px at mask edges) makes IoU 0.85-0.95 unreachable for ~10 px objects. Most of the ceiling is not achievable.
- FINAL METHOD: v3 (freeze-v3). Stop box-precision work; next: write the paper.
