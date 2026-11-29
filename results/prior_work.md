# Prior work: Ilyas, Freeman & Rottmann (ECCV 2024 Workshops)

"On the Potential of Open-Vocabulary Models for Object Detection in Unusual Street Scenes"
arXiv: https://arxiv.org/abs/2408.11221 (tables below taken from the arXiv HTML version;
some cells there are garbled and are marked "unclear" — check against the PDF)

AP = COCO-style AP50:95 unless stated.

## Models

| Model | Backbone | Pre-training data |
|---|---|---|
| Grounding DINO (Grounding-DINO-T) | Swin-T | O365, GoldG, Cap4M |
| YOLO-World (YOLO-World-L) | YOLOv8-L | O365, GoldG |
| OmDet-Turbo | image backbone not stated | O365, GoldG |
| MDETR | conv. backbone + RoBERTa | VG, COCO, Flickr30k |
| YOLOv8-L (closed-set baseline) | YOLOv8-L | COCO |
| VOS (OOD baseline) | ResNet-50 | BDD100K |

No checkpoint names or versions are given.

## Prompts

| Dataset | Prompts tried | Best |
|---|---|---|
| RoadObstacle21 | "foreground objects", "objects on road", "unexpected objects on road", a combined prompt | "foreground objects" |
| RoadAnomaly21 | "foreground big objects . sheep . animals"; ensemble of "animals" + "foreground big objects" | ensemble (Grounding DINO) |
| Fishyscapes L&F | "objects" | only one used |
| LostAndFound (full) | "Unusual items unexpectedly found along an isolated road", "Unexpected items abandoned scattered along a road", "Unexpected items", "Objects", "living beings" | "Objects" mostly |

They deliberately avoided naming the object classes in the images. Shorter prompts often worked better.
On RoadObstacle21, the road region was also predicted by prompting and used as a filter (prompt not stated).

## Results: RoadObstacle21 (best prompt per model)

| Model | AP | AP50 | AP_S | AP_M | AP_L |
|---|---|---|---|---|---|
| Grounding DINO, "foreground objects" | 0.483 | 0.768 (from text) | 0.243 | 0.713 | 0.805 |
| Grounding DINO, 2-prompt ensemble | 0.485 | 0.776 | 0.359 | 0.712 | 0.841 |
| OmDet-Turbo | 0.284 | 0.473 | 0.199 | 0.458 | 0.493 |
| YOLOv8-L (closed-set) | 0.215 | 0.343 | 0.125 | 0.440 | 0.551 |
| YOLO-World | 0.072 | 0.214 | unclear | 0.152 | unclear |
| MDETR | 0.067 | ~0.21 | unclear | 0.145 | unclear |
| VOS | 0.022 | 0.058 | 0.016 | 0.050 | 0.064 |

Grounding DINO at threshold 0.1: 432 true positives, 489 false positives, 125 misses.

## Results: RoadAnomaly21

| Model | AP | AP50 |
|---|---|---|
| Grounding DINO, ensemble | 0.227 | 0.333 |
| YOLO-World | 0.212 | 0.334 |
| Grounding DINO, single prompt | 0.195 | unclear |
| MDETR | 0.149 | 0.261 |
| OmDet-Turbo | 0.113 | 0.160 |

(The paper's text says YOLO-World is best here; its own table shows the ensemble slightly higher.)

## Results: Fishyscapes Lost & Found (prompt "objects")

| Model | AP | AR10 |
|---|---|---|
| Grounding DINO | 0.227 | 0.334 |
| MDETR | 0.059 | 0.184 |
| YOLO-World | 0.050 | 0.074 |
| OmDet-Turbo | 0.024 | 0.055 |

## Settings

- Score threshold 0.1 for Grounding DINO on RoadObstacle21 (one threshold per dataset).
- Image resolution: not stated.
- NMS per prompt; ensembles use a weighted average of scores (0.6/0.4, 0.8/0.2, 0.5/0.5 tested).
- Known-class filtering: not used.

## Caveats

- Prompts and thresholds were tuned on the evaluated datasets; no separate held-out set is described.
- Whether RoadObstacle21 / RoadAnomaly21 numbers are on validation or test is not stated clearly.
- The abstract's 25.4 AP on LostAndFound does not match a single table row.

## Failure modes they report

- Strong prompt dependence; models sometimes misread prompts and fail on negated prompts.
- Small or distant objects are often missed.
- Groups (e.g. a flock of sheep) are merged into one box or missed.
- The same object gets several labels with different scores.
- Road markings, gutters and drains cause false positives.
- Combining many prompts often hurt on RoadObstacle21.

## What this means for our project

- **Number to beat:** Grounding DINO, 0.483 AP on RoadObstacle21.
- **Already done by them:** a road filter by prompting. A road filter alone is not new.
- **Not done by them:** removing known objects with a closed-set detector; 2025–26 models (SAM 3, YOLOE-26); tuning only on validation data.
- **Their biggest false-positive source** (road markings, gutters) is a concrete target for our method.
