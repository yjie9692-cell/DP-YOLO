| Nominal overlap | stride | tiles/image | total tiles | label instances | duplication factor | lesions in >=2 tiles | intact in some tile | clipped in every tile |
|---|---|---|---|---|---|---|---|---|
| 0.0% | 1024 | 20.0 | 14000 | 11476 | 1.839x | 54.54% | 69.79% | 30.21% |
| 10.0% | 922 | 20.0 | 14000 | 12105 | 1.94x | 58.77% | 81.47% | 18.53% |
| 20.0% | 819 | 24.0 | 16800 | 14675 | 2.352x | 73.48% | 88.65% | 11.35% |
| 30.0% | 717 | 30.0 | 21000 | 19386 | 3.107x | 88.94% | 93.59% | 6.41% |


Nominal stride is not uniform: the right/bottom tile is edge-aligned.
* stride 1024 (0.0% nominal): inner overlap 0/0 px (x/y); edge tile overlap 512/640 px (50.0%/62.5%)
* stride 922 (10.0% nominal): inner overlap 102/102 px (x/y); edge tile overlap 206/436 px (20.1%/42.6%)
* stride 819 (20.0% nominal): inner overlap 205/205 px (x/y); edge tile overlap 716/230 px (69.9%/22.5%)
* stride 717 (30.0% nominal): inner overlap 307/307 px (x/y); edge tile overlap 308/743 px (30.1%/72.6%)
