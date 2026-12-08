"""Export Fig. 12 at journal column widths with embedded 300-dpi metadata."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt

SRC = "/root/peanut_supp/r1/Fig12_with_GT.png"
TARGETS = [
    ("Fig12_col1_85mm.png", 1004),   # 85 mm single column at 300 dpi
    ("Fig12_col2_175mm.png", 2067),  # 175 mm double column at 300 dpi
    ("Fig12_col1_85mm_600dpi.png", 2008),  # same 85 mm, 600 dpi
]

base = mpimg.imread(SRC)
h, w = base.shape[:2]
print(f"source {w} x {h} px")

for name, target_w in TARGETS:
    target_h = int(round(h * target_w / w))
    dpi = 300 if "600" not in name else 600
    fig = plt.figure(figsize=(target_w / dpi, target_h / dpi), dpi=dpi)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(base, interpolation="lanczos")
    ax.axis("off")
    fig.savefig(name, dpi=dpi)
    plt.close(fig)
    print(f"{name}: {target_w} x {target_h} px @ {dpi} dpi")
