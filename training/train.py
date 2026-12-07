"""Fine-tune DenseNet121 on chest X-rays and export the files the website needs.

Expected folders (one sub-folder per class; "normal" must exist, lower case):

    data/train/normal/*.png   data/train/pneumonia/*.png   data/train/tb/*.png ...
    data/val/<same classes>/
    data/test/<same classes>/        # held out, only used once at the end

Split by PATIENT, not by image, before you create these folders. Several images from one
patient in both train and test makes the scores look better than they are.

Run (Colab GPU is enough):
    python training/train.py --data data --out model --epochs 8

Writes model/model.onnx, labels.json, cam_weights.npy, metrics.json.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from triage.pipeline import IMG_SIZE, InvalidImage, load_prepared, normalize  # noqa: E402

EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def load_split(root: Path, classes: list[str] | None):
    if classes is None:
        classes = sorted(p.name for p in root.iterdir() if p.is_dir())
    imgs, ys, skipped = [], [], 0
    for ci, c in enumerate(classes):
        for f in sorted((root / c).rglob("*")):
            if f.suffix.lower() not in EXTS:
                continue
            try:
                imgs.append(load_prepared(f))
                ys.append(ci)
            except InvalidImage:
                skipped += 1
    print(f"{root.name}: {len(imgs)} images, {skipped} skipped, "
          f"counts={np.bincount(ys, minlength=len(classes)).tolist()}")
    return np.stack(imgs), np.array(ys), classes


class XrayDS(Dataset):
    def __init__(self, x, y, augment):
        self.x, self.y, self.augment = x, y, augment

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        img = self.x[i]
        if self.augment:
            # small geometric + brightness changes with OpenCV. No flips: heart side matters.
            rng = np.random
            m = cv2.getRotationMatrix2D((IMG_SIZE / 2, IMG_SIZE / 2), rng.uniform(-7, 7), rng.uniform(0.92, 1.08))
            m[:, 2] += rng.uniform(-0.04, 0.04, 2) * IMG_SIZE
            img = cv2.warpAffine(img, m, (IMG_SIZE, IMG_SIZE), borderMode=cv2.BORDER_REFLECT)
            img = np.clip(img.astype(np.float32) * rng.uniform(0.9, 1.1) + rng.uniform(-12, 12), 0, 255).astype(np.uint8)
        return torch.from_numpy(normalize(img)), int(self.y[i])


def make_model(n_classes: int):
    m = torchvision.models.densenet121(weights=torchvision.models.DenseNet121_Weights.IMAGENET1K_V1)
    m.classifier = nn.Linear(m.classifier.in_features, n_classes)
    return m


@torch.no_grad()
def get_logits(model, loader, dev):
    model.eval()
    out, ys = [], []
    for x, y in loader:
        out.append(model(x.to(dev)).float().cpu())
        ys.append(y)
    return torch.cat(out), torch.cat(ys)


def macro_auc(logits, y, n):
    p = F.softmax(logits, 1).numpy()
    present = [c for c in range(n) if (y.numpy() == c).any()]
    return float(np.mean([roc_auc_score((y.numpy() == c).astype(int), p[:, c]) for c in present]))


def fit_temperature(logits, y):
    """Single scalar T that makes the probabilities honest (minimises NLL on validation data)."""
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=100)

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(logits / log_t.exp(), y)
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_t.exp().item())


class ExportWrap(nn.Module):
    """DenseNet forward, but also returns the last feature map.
    Because the head is global-average-pool + linear, CAM = classifier weights . features,
    which is what Grad-CAM reduces to for this architecture. OpenCV needs no gradients."""

    def __init__(self, m):
        super().__init__()
        self.f, self.c = m.features, m.classifier

    def forward(self, x):
        f = F.relu(self.f(x))
        return self.c(f.mean(dim=(2, 3))), f


def export_onnx(model, out: Path):
    model = model.cpu().eval()
    wrap = ExportWrap(model).eval()
    dummy = torch.randn(1, 3, IMG_SIZE, IMG_SIZE)
    kwargs = dict(input_names=["input"], output_names=["logits", "features"], opset_version=13)
    try:
        torch.onnx.export(wrap, dummy, str(out / "model.onnx"), dynamo=False, **kwargs)
    except TypeError:  # older torch has no dynamo flag
        torch.onnx.export(wrap, dummy, str(out / "model.onnx"), **kwargs)
    np.save(out / "cam_weights.npy", model.classifier.weight.detach().numpy().astype(np.float32))

    # Prove that OpenCV reproduces PyTorch before anyone relies on the file.
    net = cv2.dnn.readNetFromONNX(str(out / "model.onnx"))
    net.setInput(dummy.numpy())
    lo, _ = net.forward(["logits", "features"])
    ref = wrap(dummy)[0].detach().numpy()
    diff = float(np.abs(lo.reshape(-1) - ref.reshape(-1)).max())
    print(f"OpenCV vs PyTorch max logit difference: {diff:.2e}")
    if diff > 1e-3:
        raise SystemExit("Exported ONNX does not match PyTorch. Do not deploy this model.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="model")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    root, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    xtr, ytr, classes = load_split(root / "train", None)
    xva, yva, _ = load_split(root / "val", classes)
    if "normal" not in classes:
        raise SystemExit("A class folder named 'normal' is required.")
    n = len(classes)

    counts = np.bincount(ytr, minlength=n).astype(np.float32)
    weights = torch.tensor(counts.sum() / (n * np.maximum(counts, 1)), dtype=torch.float32, device=dev)
    tl = DataLoader(XrayDS(xtr, ytr, True), batch_size=a.batch, shuffle=True, num_workers=2, drop_last=True)
    vl = DataLoader(XrayDS(xva, yva, False), batch_size=64)

    model = make_model(n).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr * 3, total_steps=a.epochs * len(tl))
    scaler = torch.amp.GradScaler("cuda", enabled=dev == "cuda")

    best, best_state = -1.0, None
    for ep in range(a.epochs):
        model.train()
        t0, tot = time.time(), 0.0
        for x, y in tl:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=dev, enabled=dev == "cuda"):
                loss = F.cross_entropy(model(x), y, weight=weights)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item()
        lg, yy = get_logits(model, vl, dev)
        auc = macro_auc(lg, yy, n)
        acc = float((lg.argmax(1) == yy).float().mean())
        print(f"epoch {ep + 1}/{a.epochs}  loss {tot / len(tl):.4f}  val macro-AUC {auc:.4f}  val acc {acc:.4f}  ({time.time() - t0:.0f}s)")
        if auc > best:
            best, best_state = auc, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model = model.to(dev)
    lg, yy = get_logits(model, vl, dev)
    temp = fit_temperature(lg, yy)
    print(f"temperature = {temp:.3f}")

    metrics = {"val_macro_auc": best, "temperature": temp}
    test_dir = root / "test"
    if test_dir.exists():
        xte, yte, _ = load_split(test_dir, classes)
        tlg, ty = get_logits(model, DataLoader(XrayDS(xte, yte, False), batch_size=64), dev)
        pred = (tlg / temp).argmax(1).numpy()
        metrics["test_macro_auc"] = macro_auc(tlg, ty, n)
        metrics["test_report"] = classification_report(ty.numpy(), pred, labels=list(range(n)), target_names=classes,
                                                       output_dict=True, zero_division=0)
        metrics["test_confusion"] = confusion_matrix(ty.numpy(), pred, labels=list(range(n))).tolist()
        print(classification_report(ty.numpy(), pred, labels=list(range(n)), target_names=classes, zero_division=0))

    export_onnx(model, out)
    (out / "labels.json").write_text(json.dumps({
        "labels": classes, "temperature": temp, "img_size": IMG_SIZE,
        "version": time.strftime("%Y-%m-%d"), "arch": "densenet121",
    }, indent=2))
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print("Saved to", out.resolve())


if __name__ == "__main__":
    main()
