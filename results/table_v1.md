# Results table v1 (Day 10 checkpoint, validation only)

Prompt "objects." for all models (winner of the Day 9 prompt study). Tesla T4, imgsz 1280 for YOLOE.
Validation: RoadObstacle21 (30 images), RoadAnomaly21 (10), Fishyscapes Lost & Found (100, main set).
Metric: COCO box AP, same settings as the OoDIS detection scorer.

| Model               | Threshold | RO21 AP | RA21 AP | FS AP | FS AR100 | ms/image          | GPU memory |
|---------------------|-----------|---------|---------|-------|----------|-------------------|------------|
| YOLOE-26s           | 0.001     | 34.2    | 9.7     | 26.6  | 42.0     | ~75 (to confirm)  | ~0.4 GB    |
| YOLOE-26l           | 0.001     | 36.3    | 27.4    | 25.7  | 36.8     | ~75               | 0.4 GB     |
| SAM 3               | 0.05      | 47.2    | 2.0     | 21.7  | 53.5     | 1945              | 5.0 GB     |
| Grounding DINO Tiny | 0.02      | 67.8    | 87.9    | 15.7  | 58.3     | 533               | 2.1 GB     |

Notes
- RO21/RA21 validation sets are tiny; Fishyscapes is used for decisions.
- High recall but low AP: real obstacles are ranked below false alarms
  (parked cars, bus, ego-car hood star). Week 3 targets these.
- Prior work (Ilyas et al. 2024) on test: GDINO-T "foreground objects" 48.3 AP on RO21.
