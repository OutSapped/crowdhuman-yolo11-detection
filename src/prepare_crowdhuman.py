import json
import random
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from huggingface_hub import snapshot_download
from PIL import Image


def main() -> None:
    work_dir = Path("crowdhuman_work")
    raw_dir = work_dir / "raw"
    images_dir = raw_dir / "images"
    eda_dir = Path("results")
    ds_dir = Path("crowdhuman_5k_yolo")
    for p in (raw_dir, images_dir, eda_dir):
        p.mkdir(parents=True, exist_ok=True)

    snapshot_download(
        repo_id="sshao0516/CrowdHuman",
        repo_type="dataset",
        local_dir=str(raw_dir),
        allow_patterns=["*annotation_train.odgt*", "*train01*"],
    )

    odgt_path = raw_dir / "annotation_train.odgt"
    img_index = {
        p.stem: p
        for ext in ("*.jpg", "*.jpeg", "*.png")
        for p in images_dir.rglob(ext)
    }

    records = []
    with open(odgt_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec["ID"] in img_index:
                records.append(rec)

    tags = Counter()
    persons_per_img, vis_ratios = [], []
    ignored_count = 0
    for rec in records:
        valid = 0
        for obj in rec.get("gtboxes", []):
            tag = obj.get("tag", "unknown")
            tags[tag] += 1
            if obj.get("extra", {}).get("ignore", 0) == 1 or tag != "person":
                ignored_count += 1
                continue
            valid += 1
            _, _, fw, fh = obj["fbox"]
            _, _, vw, vh = obj["vbox"]
            if fw > 0 and fh > 0 and vw >= 0 and vh >= 0:
                vis_ratios.append(min(1.0, (vw * vh) / (fw * fh)))
        persons_per_img.append(valid)

    print("Tags:", dict(tags), "Filtered:", ignored_count)
    print(f"Mean={np.mean(persons_per_img):.2f}, Median={np.median(persons_per_img):.1f}, Max={np.max(persons_per_img)}")
    print(f"Visible ratio mean={np.mean(vis_ratios):.3f}, <0.5: {np.mean(np.array(vis_ratios) < 0.5) * 100:.1f}%")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].hist(np.clip(persons_per_img, 0, 80), bins=40, color="#2563eb", edgecolor="white")
    axes[0].set_title("Число людей на изображении (clip 80)")
    axes[1].hist(vis_ratios, bins=25, color="#0d9488", edgecolor="white")
    axes[1].set_title("Коэффициент видимости (vbox / fbox)")
    plt.tight_layout()
    plt.savefig(eda_dir / "eda_distributions.png", dpi=150)

    random.seed(42)
    candidates = [
        r for r in records
        if any(o.get("tag") == "person" and o.get("extra", {}).get("ignore", 0) != 1 for o in r.get("gtboxes", []))
    ]
    random.shuffle(candidates)

    selected = []
    for rec in candidates:
        if len(selected) >= 5000:
            break
        img_path = img_index[rec["ID"]]
        with Image.open(img_path) as im:
            w_img, h_img = im.size
        lines = []
        for obj in rec.get("gtboxes", []):
            if obj.get("tag") != "person" or obj.get("extra", {}).get("ignore", 0) == 1:
                continue
            x, y, w, h = obj["fbox"]
            x1, y1 = max(0.0, float(x)), max(0.0, float(y))
            x2, y2 = min(float(w_img), float(x + w)), min(float(h_img), float(y + h))
            bw, bh = x2 - x1, y2 - y1
            if bw < 2.0 or bh < 2.0:
                continue
            lines.append(f"0 {(x1 + x2) / 2 / w_img:.6f} {(y1 + y2) / 2 / h_img:.6f} {bw / w_img:.6f} {bh / h_img:.6f}")
        if lines:
            selected.append((rec["ID"], img_path, lines))

    splits = {"train": selected[:4000], "val": selected[4000:4500], "test": selected[4500:5000]}
    for split_name, items in splits.items():
        (ds_dir / "images" / split_name).mkdir(parents=True, exist_ok=True)
        (ds_dir / "labels" / split_name).mkdir(parents=True, exist_ok=True)
        for img_id, src_img, lines in items:
            dst_img = ds_dir / "images" / split_name / f"{img_id}{src_img.suffix.lower()}"
            if not dst_img.exists():
                dst_img.symlink_to(src_img.resolve())
            (ds_dir / "labels" / split_name / f"{img_id}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
