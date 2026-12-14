# Test submission (single, final)
- Method: freeze-v1 (tiles 2x2 + edge fix, GDINO-T + YOLOE-26s "objects.", road support, rank fusion w 0.95)
- Run: test_final, made with commit 16877c5, test run finished Mon 7 Dec 17:40
- Zip md5: c9299c837213a5ba321baf2f9a50ec88
- Boxes: fishyscapes 223900 (2239 images), roadobstacle 41097 (412), roadanomaly 9737 (100); top 100 per image
- Official verify_submission.py --task detection: passed
- Note: the 100 Fishyscapes val images used for tuning are part of the Fishyscapes test set (4.5%).
- Uploaded: 8 Dec 2026 | Unified AP 41.96 | FS 35.56 | RA 16.71 | RO 52.37 | rank 3 of 5 visible entries (top: 49.24)
- v3 uploaded 12 Dec 2026: Unified AP 42.24, 3rd place on the public leaderboard (mahdi_sh9)
