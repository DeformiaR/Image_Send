import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image
from pathlib import Path
import pandas as pd

IMAGE_ROOT = r"D:\Senior_WorkTable\Image_processing_project\images"
OVERRIDE_PATH = r"D:\Senior_WorkTable\Image_processing_project\bbox_overrides.csv"
TO_FIX = ["leftIMG_3995.jpg", "leftIMG_1084.jpg"]  # add more if needed

rows = []
for name in TO_FIX:
    p = Path(IMAGE_ROOT) / name
    img = Image.open(p).convert("RGB")
    fig, ax = plt.subplots()
    ax.imshow(img)
    ax.set_title(f"Click TOP-LEFT then BOTTOM-RIGHT for {name}")
    pts = plt.ginput(2, timeout=-1)  # two clicks
    plt.close(fig)
    (x1,y1), (x2,y2) = pts
    x, y = int(min(x1,x2)), int(min(y1,y2))
    w, h = int(abs(x2 - x1)), int(abs(y2 - y1))
    rows.append({"path": name, "x": x, "y": y, "w": w, "h": h})

# write/append overrides
df = pd.DataFrame(rows, columns=["path","x","y","w","h"])
if Path(OVERRIDE_PATH).exists():
    old = pd.read_csv(OVERRIDE_PATH)
    df = pd.concat([old, df], ignore_index=True)
df.to_csv(OVERRIDE_PATH, index=False)
print(f"Saved overrides to {OVERRIDE_PATH}")
