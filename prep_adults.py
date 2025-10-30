import os
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
from PIL import Image

# ========= CONFIG =========
IMAGE_ROOT = r"D:\Senior_WorkTable\Image_processing_project\images"
ANNOT_PATH = r"D:\Senior_WorkTable\Image_processing_project\annotations.csv"
BBOX_PATH  = r"D:\Senior_WorkTable\Image_processing_project\bbox.csv"
OUTPUT_ROOT = Path(r"D:\Senior_WorkTable\Image_processing_project\processed_adults")

# (Only touch if auto-detect fails)
# Map your bbox column names -> canonical names
# Examples:
#   {"filename":"path","left":"xmin","top":"ymin","right":"xmax","bottom":"ymax"}
#   {"img":"path","x1":"xmin","y1":"ymin","x2":"xmax","y2":"ymax"}
#   {"file":"path","x":"x","y":"y","width":"w","height":"h"}
MANUAL_MAPPING = {
    "image_name": "path",
    "bbox_x": "x",
    "bbox_y": "y",
    "bbox_width": "w",
    "bbox_height": "h",
}
# =========================

OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

def parse_date(s):
    if pd.isna(s): return None
    s = str(s).strip()
    for fmt in ("%d_%m_%Y", "%Y-%m-%d", "%d/%m/%Y", "%m/%d/%Y"):
        try: return datetime.strptime(s, fmt).date()
        except Exception: pass
    try: return pd.to_datetime(s).date()
    except Exception: return None

def normp(p): return str(p).strip().replace("\\", "/")

def try_rename(df, mapping):
    # rename only keys that exist to avoid KeyErrors
    present = {k:v for k,v in mapping.items() if k in df.columns}
    if present:
        df = df.rename(columns=present)
    return df

def detect_bbox_schema(df):
    cols = set(df.columns)

    # 0) apply manual mapping if provided
    df = try_rename(df, MANUAL_MAPPING)
    cols = set(df.columns)

    # 1) normalize likely path column names
    path_candidates = [c for c in df.columns if c.lower() in
        {"path","filename","file","image","img","name"}]
    if path_candidates:
        df = df.rename(columns={path_candidates[0]: "path"})
    else:
        # if first column looks like a string path, use it
        first = df.columns[0]
        df = df.rename(columns={first:"path"})

    cols = set(df.columns)

    # 2) direct matches
    if {"xmin","ymin","xmax","ymax"}.issubset(cols):
        return "xyxy", df
    if {"x","y","w","h"}.issubset(cols):
        return "xywh", df

    # 3) common variants to canonical
    variants = [
        # xyxy
        {"x_min":"xmin","y_min":"ymin","x_max":"xmax","y_max":"ymax"},
        {"x1":"xmin","y1":"ymin","x2":"xmax","y2":"ymax"},
        {"left":"xmin","top":"ymin","right":"xmax","bottom":"ymax"},
        # xywh
        {"width":"w","height":"h"},
        {"w_pix":"w","h_pix":"h"},
        {"centre_x":"cx","centre_y":"cy"}  # in case someone stores centers
    ]
    for v in variants:
        df2 = try_rename(df, v)
        cols2 = set(df2.columns)
        if {"xmin","ymin","xmax","ymax"}.issubset(cols2):
            return "xyxy", df2
        if {"x","y","w","h"}.issubset(cols2):
            return "xywh", df2

    # 4) last resort: if we have left/top/width/height -> convert to xyxy
    ltwh = {"left","top","width","height"}
    if ltwh.issubset(cols):
        df["xmin"] = df["left"]; df["ymin"] = df["top"]
        df["xmax"] = df["left"] + df["width"]
        df["ymax"] = df["top"] + df["height"]
        return "xyxy", df

    # 5) give up
    return None, df

def resolve_image_path(rel_or_name: str) -> Path | None:
    rel = rel_or_name.strip().lstrip("./").replace("/", os.sep)
    p = Path(IMAGE_ROOT) / rel
    if p.exists(): return p
    p2 = Path(IMAGE_ROOT) / Path(rel).name
    if p2.exists(): return p2
    return None

def crop_with_bbox(img: Image.Image, row, bbtype):
    W, H = img.size
    if bbtype == "xyxy" and not pd.isna(row.get("xmin", np.nan)):
        x1 = int(max(0, row["xmin"])); y1 = int(max(0, row["ymin"]))
        x2 = int(min(W, row["xmax"])); y2 = int(min(H, row["ymax"]))
    elif bbtype == "xywh" and not pd.isna(row.get("x", np.nan)):
        x1 = int(max(0, row["x"])); y1 = int(max(0, row["y"]))
        x2 = int(min(W, x1 + row["w"])); y2 = int(min(H, y1 + row["h"]))
    else:
        return None
    if x2 <= x1 or y2 <= y1: return None
    return img.crop((x1, y1, x2, y2))

def main():
    ann = pd.read_csv(ANNOT_PATH)
    ann.columns = [c.strip().lower() for c in ann.columns]
    required = {"identity","path","orientation","date"}
    missing = required - set(ann.columns)
    if missing:
        raise ValueError(f"annotations.csv missing columns: {missing}")

    ann["date_parsed"] = ann["date"].apply(parse_date)
    ann = ann[ann["date_parsed"].notna()].copy()

    latest = ann.groupby("identity")["date_parsed"].max().reset_index().rename(columns={"date_parsed":"latest_date"})
    ann_latest = ann.merge(latest, on="identity", how="inner")
    ann_latest = ann_latest[ann_latest["date_parsed"] == ann_latest["latest_date"]].copy()
    ann_latest["path_norm"] = ann_latest["path"].apply(normp)

    bbox = pd.read_csv(BBOX_PATH)
    bbox.columns = [c.strip().lower() for c in bbox.columns]
    bbtype, bbox = detect_bbox_schema(bbox)
    if bbtype is None:
        print("Could not auto-detect bbox schema. Columns found:", list(bbox.columns))
        print("Please edit MANUAL_MAPPING at the top to map your columns to one of:")
        print("  - xyxy: path, xmin, ymin, xmax, ymax")
        print("  - xywh: path, x, y, w, h")
        raise SystemExit(1)

    # ensure we have unified 'path' column to join on
    bbox["path"] = bbox["path"].astype(str)
    bbox["path_norm"] = bbox["path"].apply(normp)

    df = ann_latest.merge(bbox, on="path_norm", how="left", suffixes=("","_bbox"))

    saved, missing_imgs, bad_bbox = 0, [], []
    rows = []

    for _, r in df.iterrows():
        fpath = resolve_image_path(r["path_norm"])
        if fpath is None:
            missing_imgs.append(r["path_norm"])
            continue
        try:
            img = Image.open(fpath).convert("RGB")
        except Exception as e:
            missing_imgs.append(f"{r['path_norm']} (open error: {e})")
            continue

        crop = crop_with_bbox(img, r, bbtype)
        if crop is None:
            bad_bbox.append(r["path_norm"])
            continue

        ident = str(r["identity"]).replace("/", "-")
        orient = str(r["orientation"]).lower()
        out_dir = OUTPUT_ROOT / ident
        out_dir.mkdir(parents=True, exist_ok=True)
        out_name = f"{orient}_{Path(fpath).stem}.jpg"
        out_path = out_dir / out_name
        crop.save(out_path, format="JPEG", quality=95)
        rows.append((ident, orient, str(out_path)))
        saved += 1

    pd.DataFrame(rows, columns=["identity","orientation","saved_path"])\
      .to_csv(OUTPUT_ROOT / "summary_saved.csv", index=False)
    pd.Series(missing_imgs, name="missing_or_failed_images")\
      .to_csv(OUTPUT_ROOT / "missing_or_failed.csv", index=False)
    pd.Series(bad_bbox, name="bad_bbox_images")\
      .to_csv(OUTPUT_ROOT / "bad_bbox.csv", index=False)

    print(f"Saved crops: {saved}")
    print(f"Missing images: {len(missing_imgs)}  |  Bad bbox: {len(bad_bbox)}")
    print(f"Output dir: {OUTPUT_ROOT}")

if __name__ == "__main__":
    main()
