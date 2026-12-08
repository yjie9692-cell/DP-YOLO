"""Fix the Concat layer indices in ultralytics/cfg/models/v12/yolov12.yaml.

The head was rewritten from WBF to Concat, but the source indices still point at the
old cascade positions, so each Concat joins features from different strides and
torch.cat fails with a channel/spatial mismatch.

Layer numbering after the backbone (10 layers, 0-8 plus the A2C2f at 4x):
  0 Conv 64 s2 | 1 Conv 128 s2 | 2 C3k2 256 | 3 Conv 256 s2 | 4 C3k2 512
  5 Conv 512 s2 | 6 A2C2f 512 (P4) | 7 Conv 1024 s2 | 8 A2C2f 1024 (P5)

Head target topology (FPN top-down, then PAN bottom-up):
  P4 out  <- up(P5)            + layer 6
  P3 out  <- up(P4)            + layer 4
  P2 out  <- up(P3)            + layer 2
  P3 PAN  <- down(P2)          + P3 from top-down (16)
  P4 PAN  <- down(P3)          + P4 from top-down (12)
  P5 PAN  <- down(P4)          + P5 backbone (8)
"""
import re
import shutil

P = "/root/yolov12/ultralytics/cfg/models/v12/yolov12.yaml"
BAK = P + ".bak_20261207"

shutil.copyfile(P, BAK)
src = open(P).read()

# old -> new source index, matched on the full Concat token so order is irrelevant
FIX = [
    ("[[-1, 8], 1, Concat", "[[-1, 6], 1, Concat"),    # FPN: P5-up + P4 backbone
    ("[[-1, 5], 1, Concat", "[[-1, 4], 1, Concat"),    # FPN: P4-up + P3 backbone
    ("[[-1, 17], 1, Concat", "[[-1, 16], 1, Concat"),  # PAN: P3-down + P3 top-down
    ("[[-1, 13], 1, Concat", "[[-1, 12], 1, Concat"),  # PAN: P4-down + P4 top-down
    ("[[-1, 9], 1, Concat", "[[-1, 8], 1, Concat"),    # PAN: P5-down + P5 backbone
]

n = 0
for old, new in FIX:
    cnt = src.count(old)
    src = src.replace(old, new)
    n += cnt
    print(f"{old:26s} -> {new:26s}  x{cnt}")

open(P, "w").write(src)
print(f"replaced {n} Concat indices; backup at {BAK}")

# show the resulting head so the change is auditable
for i, line in enumerate(src.splitlines(), 1):
    if "Concat" in line or "Detect" in line or "A2C2f" in line or "Upsample" in line:
        print(f"{i:3d} {line.strip()}")
