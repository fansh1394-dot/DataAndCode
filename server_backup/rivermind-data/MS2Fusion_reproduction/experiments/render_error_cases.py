"""Render deterministically selected diagnostic crops; not a curated success gallery."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from analyze_checkpoint_errors import diagnose_image, size_bin


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exports", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    reference = json.loads((a.exports / "stock/eval_annotations.json").read_text())
    names = {c["id"]: c["name"] for c in reference["categories"]}
    images = {im["id"]: im for im in reference["images"]}
    by_image = defaultdict(list)
    for g in reference["annotations"]:
        by_image[g["image_id"]].append(g)
    predictions, states = {}, {}
    for mode in ("stock", "match"):
        predictions[mode] = defaultdict(list)
        for d in json.loads((a.exports / mode / "eval_predictions.json").read_text()):
            predictions[mode][d["image_id"]].append(d)
        states[mode] = {}
        for image_id in images:
            found, _ = diagnose_image(by_image[image_id], predictions[mode][image_id], .25)
            states[mode].update(found)
    selected = []
    # Include ALL three small motorcycles, then the first qualifying examples by annotation ID.
    for g in reference["annotations"]:
        if names[g["category_id"]] == "Motorcycle" and size_bin(g["area"]) == "small":
            selected.append(("All small Motorcycle GT", g))
    for label, area, before, after in (("First small gained", "small", False, True),
                                       ("First small lost", "small", True, False),
                                       ("First medium Bus IoU drop >0.10", "medium", True, True)):
        for g in reference["annotations"]:
            if size_bin(g["area"]) != area or ("Bus" in label and names[g["category_id"]] != "Bus"):
                continue
            if names[g["category_id"]] == "Motorcycle":
                continue
            b = states["stock"][g["id"]]["status"] == "detected"
            m = states["match"][g["id"]]["status"] == "detected"
            if b == before and m == after:
                if "IoU drop" in label and states["stock"][g["id"]]["iou"] - states["match"][g["id"]]["iou"] <= .10:
                    continue
                selected.append((label, g))
                break
    font_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    font = ImageFont.truetype(font_path, 15) if Path(font_path).exists() else ImageFont.load_default()
    panel_w, panel_h, row_h = 360, 270, 315
    sheet = Image.new("RGB", (panel_w * 3, 65 + len(selected) * row_h), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((10, 5), "Validation crops: green=target GT; red=predictions (confidence >=0.25; up to 5 per crop)", fill="black", font=font)
    for column, text in enumerate(("Stock RGB", "Match RGB", "Infrared context (GT only)")):
        draw.text((column * panel_w + 10, 27), text, fill="black", font=font)
    metadata = []
    for row, (label, g) in enumerate(selected):
        im = images[g["image_id"]]
        rgb = Image.open(a.data / "visible/val" / im["file_name"]).convert("RGB")
        ir = Image.open(a.data / "infrared/val" / im["file_name"]).convert("RGB")
        x, y, w, h = g["bbox"]
        extent = max(96, 4 * max(w, h))
        left = max(0, min(int(x + w / 2 - extent / 2), im["width"] - int(extent)))
        top = max(0, min(int(y + h / 2 - extent / 2), im["height"] - int(extent)))
        box = (left, top, min(im["width"], left + int(extent)), min(im["height"], top + int(extent)))
        title = f'{label}: {im["file_name"]}, {names[g["category_id"]]}, {w:.0f}x{h:.0f}px'
        draw.text((10, 65 + row * row_h), title, fill="black", font=font)
        for column, mode in enumerate(("stock", "match", "infrared")):
            crop = (ir if mode == "infrared" else rgb).crop(box).resize((panel_w, panel_h))
            d = ImageDraw.Draw(crop)
            sx, sy = panel_w / (box[2] - box[0]), panel_h / (box[3] - box[1])
            def rectangle(b):
                xx, yy, ww, hh = b
                return [(xx - box[0]) * sx, (yy - box[1]) * sy, (xx + ww - box[0]) * sx, (yy + hh - box[1]) * sy]
            if mode != "infrared":
                candidates = [q for q in predictions[mode][g["image_id"]] if q["score"] >= .25 and
                              q["bbox"][0] < box[2] and q["bbox"][0] + q["bbox"][2] > box[0] and
                              q["bbox"][1] < box[3] and q["bbox"][1] + q["bbox"][3] > box[1]]
                for q in sorted(candidates, key=lambda q: -q["score"])[:5]:
                    coords = rectangle(q["bbox"])
                    d.rectangle(coords, outline="#ff4040", width=2)
                    d.text((max(0, coords[0]), max(0, coords[1] - 17)), f'{names[q["category_id"]]} {q["score"]:.2f}', fill="#ff4040", font=font)
            d.rectangle(rectangle(g["bbox"]), outline="#00ff80", width=3)
            sheet.paste(crop, (column * panel_w, 90 + row * row_h))
        metadata.append({"selection": label, "annotation": g, "image": im["file_name"], "crop": box,
                         "stock": states["stock"][g["id"]], "match": states["match"][g["id"]]})
    a.output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(a.output)
    a.output.with_suffix(".json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved {len(selected)} fixed-rule cases: {a.output}")


if __name__ == "__main__":
    main()
