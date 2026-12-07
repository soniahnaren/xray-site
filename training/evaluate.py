"""Test the exported model, through the same OpenCV code the website uses, on a dataset it never saw.

    python training/evaluate.py --data external_data --model model

`external_data/<class>/*.png` with class names that exist in model/labels.json (a subset is fine).
A big drop compared with the internal test set means the model learned the source of the images
(scanner, hospital, text markers) and not the disease.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from triage.pipeline import InvalidImage, Triage, decode_gray, preprocess, _softmax  # noqa: E402

EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default="model")
    a = ap.parse_args()
    tri = Triage(a.model)
    labels = tri.labels
    n = len(labels)
    conf = np.zeros((n, n), int)
    skipped = 0
    probs_all, y_all = [], []
    for cdir in sorted(p for p in Path(a.data).iterdir() if p.is_dir()):
        if cdir.name not in labels:
            print(f"ignoring folder '{cdir.name}' (not in labels.json)")
            continue
        yi = labels.index(cdir.name)
        for f in sorted(cdir.rglob("*")):
            if f.suffix.lower() not in EXTS:
                continue
            try:
                lg, _ = tri._forward(preprocess(decode_gray(f.read_bytes()), tri.size))
            except InvalidImage:
                skipped += 1
                continue
            p = _softmax(lg / tri.temperature)
            conf[yi, int(p.argmax())] += 1
            probs_all.append(p)
            y_all.append(yi)
    total = conf.sum()
    print(f"\n{total} images evaluated, {skipped} skipped\n")
    print("rows = true class, columns = predicted:")
    print("            " + " ".join(f"{l[:9]:>9}" for l in labels))
    for i, l in enumerate(labels):
        print(f"{l[:11]:>11} " + " ".join(f"{conf[i, j]:>9}" for j in range(n)))
    print()
    out = {"images": int(total), "per_class_recall": {}}
    for i, l in enumerate(labels):
        if conf[i].sum():
            out["per_class_recall"][l] = round(conf[i, i] / conf[i].sum(), 3)
            print(f"recall {l:>10}: {out['per_class_recall'][l]:.3f}  ({conf[i].sum()} images)")
    print(f"overall accuracy: {np.trace(conf) / max(total, 1):.3f}")
    try:
        from sklearn.metrics import roc_auc_score
        P, Y = np.array(probs_all), np.array(y_all)
        aucs = [roc_auc_score((Y == c).astype(int), P[:, c]) for c in range(n) if 0 < (Y == c).sum() < len(Y)]
        if aucs:
            out["macro_auc"] = round(float(np.mean(aucs)), 4)
            print(f"macro AUC: {out['macro_auc']:.4f}")
    except ImportError:
        pass
    Path(a.model, "external_eval.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
