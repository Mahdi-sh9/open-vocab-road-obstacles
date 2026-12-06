# Results table v2 (Day 15 checkpoint, validation only)

Each row adds one step. Main set: Fishyscapes L&F val (100 images). RO21/RA21 val are tiny (30/10).

| Step                                         | RO AP | RA AP | FS AP | FS AR100 |
|----------------------------------------------|-------|-------|-------|----------|
| GDINO-T "foreground objects." (paper setup)  | 71.0  | 91.5  | 12.2  | 51.4     |
| + prompt "objects."                          | 67.8  | 87.9  | 15.7  | 58.3     |
| + known-object removal (RF-DETR, soft)       | 67.8  | 76.5  | 26.2  | 56.6     |
| + ego-car star filter (FS camera)            | 67.8  | 76.5  | 28.4  | 56.6     |
| + fusion with YOLOE-26s (w 0.9)              | 58.7  | 45.6  | 34.8  | 56.6     |
| + 2x2 tiling (both models)                   | 66.5  | 18.6  | 40.5  | 65.4     |
| + tile edge fix  = current method            | 68.2  | 28.9  | 43.2  | 66.2     |
| current method, GDINO path only (no fusion)  | 70.9  | 70.4  | 29.5  | 66.2     |
| Baseline YOLOE-26s "objects."                | 34.2  | 9.7   | 26.6  | 42.0     |
| Baseline SAM 3 "objects."                    | 47.2  | 2.0   | 21.7  | 53.5     |

FS by object size (AP / recall): small 22.0 -> 34.8 / 41.2 -> 55.3; medium 56.4 -> 71.6; large 39.5 -> 62.0,
but large recall 93.8 -> 77.5 (a step removes some large obstacles; check in Week 4).
Speed: about 3 s per image on a Tesla T4 (GDINO with tiles 2.8 s, YOLOE with tiles 0.2 s, RF-DETR).
