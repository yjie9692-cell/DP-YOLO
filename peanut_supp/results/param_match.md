| config | params (M) | GFLOPs @640 | note |
|---|---|---|---|
| yolov8m.pt | 25.903 | 79.3 | reference / pretrained |
| yolo11m.pt | 20.115 | 68.5 | reference / pretrained |
| yolov12m.pt (official baseline) | 20.201 | 68.1 | reference / pretrained |
| DP-YOLO (P2 head) | 13.483 | 45.0 | proposed |
| baseline 3-level (shipped m scale) | 13.2 | 32.5 | same trunk, no P2 head |
| sweep d=0.34 w=0.75 | 13.2 | None | |delta|=0.280 M vs target 13.48 M |
| sweep d=0.5 w=0.75 | 13.2 | None | |delta|=0.280 M vs target 13.48 M |
| sweep d=0.67 w=0.75 | 13.2 | None | |delta|=0.280 M vs target 13.48 M |
| sweep d=0.75 w=0.65 | 13.114 | None | |delta|=0.366 M vs target 13.48 M |
