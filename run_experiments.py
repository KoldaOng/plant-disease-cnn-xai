# ── stdlib ─────────────────────────────────────────────────────────────────
import os, csv, random, copy, warnings, argparse, time
from pathlib import Path

# ── third-party ─────────────────────────────────────────────────────────────
import numpy as np
from tqdm.auto import tqdm  # auto-detects Jupyter vs terminal
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms, models

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)

# XAI
import cv2
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
import lime
from lime import lime_image
from skimage.segmentation import mark_boundaries
import shap

# YOLOv8
try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False
    warnings.warn("ultralytics not installed – YOLOv8 will be skipped.")

warnings.filterwarnings("ignore")

# ═══════════════════════════════════════════════════════════════════════════
# CONFIG
# ═══════════════════════════════════════════════════════════════════════════

DATASET_DIR   = Path("<dataset filepath>")
OUTPUT_ROOT   = Path("<results filepath>")
EPOCHS        = 50
BATCH_SIZE    = 32
LR            = 1e-4
TRAIN_RATIO   = 0.80
STD_IMG_SIZE  = 224          # InceptionV3 gets its own 299 internally
XAI_INTERVAL  = 10           # run XAI every N epochs
NUM_WORKERS   = 4
SEED          = 42
DEVICE        = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── Scaled (fp16) config ──────────────────────────────────────────
SCALED_IMG_SIZE = 1024        # resize target for scaled experiment
# fp16 mixed precision halves VRAM usage, enabling 1024×1024 on L4 (23GB)
# Batch size is reduced to 8 to stay within memory budget at this resolution
SCALED_BATCH_SIZE = 8

# ═══════════════════════════════════════════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════════════════════════════════════════

def is_completed(model_name: str, out_dir: Path) -> bool:
    """Check if a model has already fully completed training."""
    log = out_dir / "completed_models.txt"
    if not log.exists():
        return False
    completed = log.read_text().splitlines()
    return model_name in completed


def mark_completed(model_name: str, out_dir: Path):
    """Mark a model as fully completed in the log file."""
    log = out_dir / "completed_models.txt"
    with open(log, "a") as f:
        f.write(model_name + "\n")
    tqdm.write(f"[{model_name}] Marked as completed in {log}")


def seed_everything(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True

def make_dir(*parts) -> Path:
    p = Path(*parts)
    p.mkdir(parents=True, exist_ok=True)
    return p

# ═══════════════════════════════════════════════════════════════════════════
# TRANSFORMS
# ═══════════════════════════════════════════════════════════════════════════

MEAN = [0.485, 0.456, 0.406]
STD  = [0.229, 0.224, 0.225]

def get_transforms(img_size: int = STD_IMG_SIZE, augment: bool = True):
    if augment:
        train_tf = transforms.Compose([
            transforms.Resize((img_size + 32, img_size + 32)),
            transforms.RandomCrop(img_size),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.ColorJitter(brightness=0.3, contrast=0.3,
                                   saturation=0.2, hue=0.1),
            transforms.RandomRotation(20),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ])
    else:
        # Non-augmented train transform (resize + normalise only)
        train_tf = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ])

    test_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    return train_tf, test_tf

# ═══════════════════════════════════════════════════════════════════════════
# DATASET LOADER
# ═══════════════════════════════════════════════════════════════════════════

def load_datasets(dataset_dir: Path, img_size: int = STD_IMG_SIZE):
    """
    Loads the full ImageFolder dataset then splits 80/20 train/test.
    Returns (train_loader, test_loader, class_names, num_classes).
    """
    train_tf, test_tf = get_transforms(img_size, augment=True)

    # Load full dataset with no transform; each subset gets its own tf
    full_ds = datasets.ImageFolder(root=str(dataset_dir), transform=None)
    class_names = full_ds.classes
    num_classes = len(class_names)

    n_train = int(len(full_ds) * TRAIN_RATIO)
    n_test  = len(full_ds) - n_train

    # Reproducible split
    train_subset, test_subset = random_split(
        full_ds, [n_train, n_test],
        generator=torch.Generator().manual_seed(SEED)
    )

    # Apply separate transforms via wrapper
    class SubsetWithTransform(torch.utils.data.Dataset):
        def __init__(self, subset, transform):
            self.subset    = subset
            self.transform = transform
        def __len__(self):
            return len(self.subset)
        def __getitem__(self, idx):
            img, label = self.subset[idx]
            # img is a PIL image because full_ds.transform is None
            if self.transform:
                img = self.transform(img)
            return img, label

    train_ds = SubsetWithTransform(train_subset, train_tf)
    test_ds  = SubsetWithTransform(test_subset,  test_tf)

    pin = (NUM_WORKERS > 0 and DEVICE.type == "cuda")
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=NUM_WORKERS, pin_memory=pin)
    test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=NUM_WORKERS, pin_memory=pin)

    print(f"[Dataset] {len(full_ds)} total | {n_train} train | {n_test} test")
    print(f"[Dataset] {num_classes} classes: {class_names}")
    return train_loader, test_loader, class_names, num_classes

# ═══════════════════════════════════════════════════════════════════════════
# MODEL BUILDERS
# ═══════════════════════════════════════════════════════════════════════════

def build_alexnet(num_classes: int):
    m = models.alexnet(weights=models.AlexNet_Weights.DEFAULT)
    m.classifier[6] = nn.Linear(4096, num_classes)
    return m, 224, m.features[-1]   # (model, img_size, grad_cam_layer)

def build_vgg16(num_classes: int):
    m = models.vgg16(weights=models.VGG16_Weights.DEFAULT)
    m.classifier[6] = nn.Linear(4096, num_classes)
    return m, 224, m.features[-1]

def build_inceptionv3(num_classes: int):
    m = models.inception_v3(weights=models.Inception_V3_Weights.DEFAULT,
                            aux_logits=True)
    m.AuxLogits.fc = nn.Linear(768, num_classes)
    m.fc           = nn.Linear(2048, num_classes)
    return m, 299, m.Mixed_7c

def build_efficientnet_b0(num_classes: int):
    m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
    m.classifier[1] = nn.Linear(1280, num_classes)
    return m, 224, m.features[-1]

def build_resnext101(num_classes: int):
    m = models.resnext101_32x8d(
        weights=models.ResNeXt101_32X8D_Weights.DEFAULT)
    m.fc = nn.Linear(2048, num_classes)
    return m, 224, m.layer4[-1]

MODEL_REGISTRY = {
    "AlexNet"        : build_alexnet,
    "VGG16"          : build_vgg16,
    "InceptionV3"    : build_inceptionv3,
    "EfficientNet_B0": build_efficientnet_b0,
    "ResNeXt101"     : build_resnext101,
}

# ═══════════════════════════════════════════════════════════════════════════
# TRAINING LOOP (PyTorch models)
# ═══════════════════════════════════════════════════════════════════════════

def train_one_epoch(model, loader, criterion, optimizer,
                    is_inception=False, desc="  Train"):
    model.train()
    running_loss, correct, total = 0.0, 0, 0

    batch_bar = tqdm(loader, desc=desc, leave=False,
                     unit="batch", dynamic_ncols=True)
    for imgs, labels in batch_bar:
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()

        if is_inception:
            outputs, aux = model(imgs)
            loss = criterion(outputs, labels) + 0.4 * criterion(aux, labels)
        else:
            outputs = model(imgs)
            loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item() * imgs.size(0)
        _, preds = outputs.max(1)
        correct  += preds.eq(labels).sum().item()
        total    += labels.size(0)

        batch_bar.set_postfix(loss=f"{running_loss/total:.4f}",
                              acc=f"{correct/total:.4f}")

    return running_loss / total, correct / total


def eval_model(model, loader):
    model.eval()
    all_preds, all_labels = [], []
    running_loss, total   = 0.0, 0
    criterion = nn.CrossEntropyLoss()

    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            outputs = model(imgs)

            # InceptionV3 eval returns plain tensor, not InceptionOutputs
            if isinstance(outputs, tuple):
                outputs = outputs[0]

            loss = criterion(outputs, labels)
            running_loss += loss.item() * imgs.size(0)
            _, preds = outputs.max(1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            total += labels.size(0)

    return running_loss / total, all_preds, all_labels


def compute_metrics(preds, labels, class_names):
    acc = accuracy_score(labels, preds)
    prec_per   = precision_score(labels, preds, average=None,
                                 zero_division=0, labels=list(range(len(class_names))))
    rec_per    = recall_score(labels, preds, average=None,
                               zero_division=0, labels=list(range(len(class_names))))
    f1_per     = f1_score(labels, preds, average=None,
                          zero_division=0, labels=list(range(len(class_names))))
    prec_macro = precision_score(labels, preds, average="macro", zero_division=0)
    rec_macro  = recall_score(labels, preds, average="macro", zero_division=0)
    f1_macro   = f1_score(labels, preds, average="macro", zero_division=0)
    return dict(
        accuracy=acc,
        precision_per=prec_per.tolist(),
        recall_per=rec_per.tolist(),
        f1_per=f1_per.tolist(),
        precision_macro=prec_macro,
        recall_macro=rec_macro,
        f1_macro=f1_macro,
    )

# ═══════════════════════════════════════════════════════════════════════════
# RELOAD COMPLETED MODEL RESULTS
# ═══════════════════════════════════════════════════════════════════════════

def _find_yolo_best_pt(run_name: str, out_dir: Path):
    """Searches all likely locations for a YOLO best.pt file."""
    import glob as _glob
    candidates = [
        out_dir / run_name / "weights" / "best.pt",
        Path("runs") / "classify" / run_name / "weights" / "best.pt",
        Path.home() / "runs" / "classify" / run_name / "weights" / "best.pt",
    ]
    for p in candidates:
        if p.exists():
            return p
    matches = _glob.glob(
        str(Path.home() / "**" / run_name / "weights" / "best.pt"),
        recursive=True)
    return Path(matches[0]) if matches else None


def _find_yolo_results_csv(run_name: str, out_dir: Path, best_pt: Path):
    """Searches all likely locations for a YOLO results.csv file."""
    import glob as _glob
    candidates = [
        out_dir / run_name / "results.csv",
        Path("runs") / "classify" / run_name / "results.csv",
        Path.home() / "runs" / "classify" / run_name / "results.csv",
    ]
    # Also try sibling of best.pt (weights/ → parent → results.csv)
    if best_pt is not None:
        candidates.insert(0, best_pt.parent.parent / "results.csv")
    for p in candidates:
        if p.exists():
            return p
    matches = _glob.glob(
        str(Path.home() / "**" / run_name / "results.csv"),
        recursive=True)
    return Path(matches[0]) if matches else None


def _read_yolo_best_epoch(results_csv: Path):
    """
    Reads Ultralytics results.csv and returns (best_epoch, best_top1_acc).
    Best epoch = epoch with highest val top-1 accuracy.
    """
    if results_csv is None or not results_csv.exists():
        return "N/A", "N/A"
    try:
        import csv as _csv
        best_acc, best_epoch = -1.0, "N/A"
        with open(results_csv) as f:
            reader = _csv.DictReader(f)
            for i, row in enumerate(reader, 1):
                key = [k for k in row if "accuracy_top1" in k.lower()]
                if key:
                    acc = float(row[key[0]].strip())
                    if acc > best_acc:
                        best_acc   = acc
                        best_epoch = i
        return best_epoch, round(best_acc, 4)
    except Exception as e:
        print(f" ⚠  Could not read results.csv: {e}")
        return "N/A", "N/A"


def _read_yolo_timing(run_name: str, out_dir: Path):
    """
    Reads timing from timing_summary.csv generated by estimate_training_time.py.
    Falls back to N/A if not found.
    """
    timing_csv = out_dir / "timing_summary.csv"
    if not timing_csv.exists():
        return "N/A", "N/A"
    try:
        import csv as _csv
        with open(timing_csv) as f:
            reader = _csv.DictReader(f)
            for row in reader:
                if row["Model"].strip() == run_name:
                    avg_s   = row.get("Avg_Epoch_s", "N/A").strip()
                    total_s = row.get("Total_Estimated_s", "N/A").strip()
                    avg_s   = float(avg_s)   if avg_s   != "N/A" else "N/A"
                    total_s = float(total_s) if total_s != "N/A" else "N/A"
                    return avg_s, total_s
    except Exception as e:
        print(f" ⚠  Could not read timing_summary.csv: {e}")
    return "N/A", "N/A"


def reload_yolo_result(run_name: str, out_dir: Path,
                       dataset_dir: Path, img_size: int) -> dict:
    """
    Reloads YOLOv8 metrics by running inference with the saved best.pt
    against the same held-out test split used during training.
    Also recovers best epoch from results.csv and timing from timing_summary.csv.
    """
    if not YOLO_AVAILABLE:
        return None

    # ── Find best.pt ────────────────────────────────────────────────────
    best_ckpt = _find_yolo_best_pt(run_name, out_dir)
    if best_ckpt is None:
        print(f" ⚠  [{run_name}] best.pt not found — cannot reload")
        return None
    print(f" ↺  [{run_name}] Reloading from {best_ckpt}")

    # ── Recover best epoch from results.csv ─────────────────────────────
    results_csv              = _find_yolo_results_csv(run_name, out_dir, best_ckpt)
    best_epoch, best_val_acc = _read_yolo_best_epoch(results_csv)
    if results_csv:
        print(f" ↺  [{run_name}] Best epoch from results.csv: "
              f"ep{best_epoch} (top1={best_val_acc})")
    else:
        print(f" ⚠  [{run_name}] results.csv not found — best epoch unknown")

    # ── Recover timing from timing_summary.csv ───────────────────────────
    avg_epoch_time, total_time = _read_yolo_timing(run_name, out_dir)
    if avg_epoch_time != "N/A":
        print(f" ↺  [{run_name}] Timing from timing_summary.csv: "
              f"avg={avg_epoch_time}s | total={total_time/60:.1f}min")
    else:
        print(f" ⚠  [{run_name}] timing_summary.csv not found — "
              f"run estimate_training_time.py to recover timing")

    # ── Run inference ────────────────────────────────────────────────────
    best_model = YOLO(str(best_ckpt))
    val_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
    ])
    full_ds     = datasets.ImageFolder(root=str(dataset_dir), transform=val_tf)
    class_names = full_ds.classes
    n_train     = int(len(full_ds) * TRAIN_RATIO)
    n_val       = len(full_ds) - n_train
    _, val_sub  = random_split(
        full_ds, [n_train, n_val],
        generator=torch.Generator().manual_seed(SEED))

    loader = DataLoader(val_sub, batch_size=BATCH_SIZE,
                        shuffle=False, num_workers=NUM_WORKERS)
    all_preds, all_labels = [], []
    for imgs, lbls in tqdm(loader, desc=f"  [{run_name}] inference", leave=False):
        for i in range(imgs.size(0)):
            np_img = (imgs[i].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
            res    = best_model.predict(np_img, verbose=False)
            all_preds.append(int(res[0].probs.top1))
            all_labels.append(int(lbls[i]))

    metrics = compute_metrics(all_preds, all_labels, class_names)

    from sklearn.metrics import classification_report as cr
    rp_path = out_dir / f"{run_name}_classification_report.txt"
    rp_path.parent.mkdir(parents=True, exist_ok=True)
    with open(rp_path, "w") as f:
        f.write(cr(all_labels, all_preds,
                   target_names=class_names, zero_division=0))

    plot_confusion_matrix(all_preds, all_labels, class_names, run_name, out_dir)

    print(f" — [{run_name}] Metrics reloaded — "
          f"acc={metrics['accuracy']:.4f} | f1={metrics['f1_macro']:.4f}")

    return dict(
        best_epoch=best_epoch,
        best_val_acc=best_val_acc,
        best_train_loss=0.0,
        avg_epoch_time_s=avg_epoch_time,
        total_train_time_s=total_time,
        metrics=metrics,
        all_preds=all_preds,
        all_labels=all_labels,
    )


def reload_completed_result(model_name: str, builder_fn, out_dir: Path,
                             dataset_dir: Path, img_size: int,
                             is_scaled: bool = False) -> dict:
    """
    Re-evaluates a completed model by loading its saved best weights and
    running inference on the same held-out test set. This ensures skipped
    models still contribute full metrics to the final CSV.
    """
    suffix   = "_scaled" if is_scaled else ""
    ckpt_key = f"{model_name}{suffix}"
    ckpt_path = out_dir / f"{ckpt_key}_best.pth"

    if not ckpt_path.exists():
        print(f" ⚠  [{ckpt_key}] No best.pth found at {ckpt_path} — skipping reload")
        return None

    print(f" ↺  [{ckpt_key}] Reloading metrics from {ckpt_path}")

    # Build model with correct num_classes
    full_ds     = datasets.ImageFolder(root=str(dataset_dir), transform=None)
    class_names = full_ds.classes
    num_classes = len(class_names)

    # Handle InceptionV3 specially for scaled pipeline
    if model_name == "InceptionV3" and is_scaled:
        m = models.inception_v3(
            weights=None, aux_logits=True)
        m.AuxLogits.fc = nn.Linear(768, num_classes)
        m.fc = nn.Linear(2048, num_classes)
        m.aux_logits = False
    else:
        m, _, _ = builder_fn(num_classes)

    ckpt = torch.load(ckpt_path, map_location=DEVICE)
    m.load_state_dict(ckpt["model_state_dict"])
    m = m.to(DEVICE)
    m.eval()

    best_epoch      = ckpt.get("epoch", "?")
    best_train_loss = ckpt.get("train_loss", 0.0)

    # Recover timing from saved history if available
    saved_history  = ckpt.get("history", {})
    epoch_times    = saved_history.get("epoch_times", [])
    avg_epoch_time = round(sum(epoch_times) / len(epoch_times), 2) if epoch_times else "N/A"
    total_time     = round(sum(epoch_times), 2) if epoch_times else "N/A"

    # Rebuild same test split
    batch = SCALED_BATCH_SIZE if is_scaled else BATCH_SIZE
    _, test_loader, class_names, _ = (
        load_scaled_datasets(dataset_dir) if is_scaled
        else load_datasets(dataset_dir, img_size=img_size)
    )

    _, final_preds, final_labels = eval_model(m, test_loader)
    metrics = compute_metrics(final_preds, final_labels, class_names)

    # Save classification report
    from sklearn.metrics import classification_report as cr
    rp_path = out_dir / f"{ckpt_key}_classification_report.txt"
    with open(rp_path, "w") as f:
        f.write(cr(final_labels, final_preds,
                   target_names=class_names, zero_division=0))
    print(f" — [{ckpt_key}] Metrics reloaded — "
          f"acc={metrics['accuracy']:.4f} | "
          f"f1={metrics['f1_macro']:.4f}")

    return dict(
        best_epoch=best_epoch,
        best_train_loss=best_train_loss,
        avg_epoch_time_s=avg_epoch_time,
        total_train_time_s=total_time,
        metrics=metrics,
        all_preds=final_preds,
        all_labels=final_labels,
    )


# ═══════════════════════════════════════════════════════════════════════════
# CSV EXPORT
# ═══════════════════════════════════════════════════════════════════════════

def export_metrics_csv(all_results: dict, class_names: list, out_dir: Path):
    csv_path = out_dir / "metrics_summary.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        # Header
        per_class_headers = []
        for cn in class_names:
            per_class_headers += [f"prec_{cn}", f"rec_{cn}", f"f1_{cn}"]
        writer.writerow(
            ["Model", "Best_Epoch", "Accuracy",
             "Macro_Precision", "Macro_Recall", "Macro_F1",
             "Avg_Epoch_Time_s", "Total_Train_Time_s"]
            + per_class_headers
        )
        for model_name, res in all_results.items():
            m = res["metrics"]
            row = [
                model_name, res["best_epoch"],
                round(m["accuracy"], 4),
                round(m["precision_macro"], 4),
                round(m["recall_macro"], 4),
                round(m["f1_macro"], 4),
                res.get("avg_epoch_time_s", "N/A"),
                res.get("total_train_time_s", "N/A"),
            ]
            for i in range(len(class_names)):
                row += [
                    round(m["precision_per"][i], 4) if i < len(m["precision_per"]) else "N/A",
                    round(m["recall_per"][i], 4)    if i < len(m["recall_per"])    else "N/A",
                    round(m["f1_per"][i], 4)        if i < len(m["f1_per"])        else "N/A",
                ]
            writer.writerow(row)
    print(f"[CSV] Saved → {csv_path}")

    # Per-model detailed classification report
    for model_name, res in all_results.items():
        if not res.get("all_labels"):
            continue   # skip models with no predictions (e.g. skipped models)
        rp_path = out_dir / f"{model_name}_classification_report.txt"
        with open(rp_path, "w") as f:
            f.write(classification_report(
                res["all_labels"], res["all_preds"],
                target_names=class_names, zero_division=0
            ))

# ═══════════════════════════════════════════════════════════════════════════
# CONFUSION MATRIX
# ═══════════════════════════════════════════════════════════════════════════

def plot_confusion_matrix(preds, labels, class_names, model_name, out_dir):
    cm = confusion_matrix(labels, preds, labels=list(range(len(class_names))))
    cm_norm = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-9)

    fig, ax = plt.subplots(figsize=(max(12, len(class_names)),
                                    max(10, len(class_names) - 2)))
    sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names,
                linewidths=0.5, ax=ax)
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("True", fontsize=12)
    ax.set_title(f"Confusion Matrix – {model_name}", fontsize=14)
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    plt.tight_layout()
    save_path = out_dir / f"{model_name}_confusion_matrix.png"
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[CM] {model_name} → {save_path}")

# ═══════════════════════════════════════════════════════════════════════════
# ACC / LOSS GRAPHS
# ═══════════════════════════════════════════════════════════════════════════

def plot_acc_loss(history: dict, model_name: str, out_dir: Path):
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(epochs, history["train_loss"], label="Train", marker="o", ms=3)
    ax1.set_title(f"{model_name} – Loss")
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Loss")
    ax1.legend(); ax1.grid(alpha=0.3)

    # Mark best epoch (lowest train loss)
    best_ep = int(np.argmin(history["train_loss"])) + 1
    ax1.axvline(best_ep, color="red", linestyle="--", alpha=0.5,
                label=f"Best epoch {best_ep}")
    ax1.legend()

    ax2.plot(epochs, history["train_acc"], label="Train", marker="o", ms=3)
    ax2.set_title(f"{model_name} – Accuracy")
    ax2.set_xlabel("Epoch"); ax2.set_ylabel("Accuracy")
    ax2.legend(); ax2.grid(alpha=0.3)

    plt.suptitle(model_name, fontsize=14)
    plt.tight_layout()
    save_path = out_dir / f"{model_name}_acc_loss.png"
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[Graph] {model_name} → {save_path}")

# ═══════════════════════════════════════════════════════════════════════════
# GRAD-CAM
# ═══════════════════════════════════════════════════════════════════════════

def run_gradcam(model, target_layer, sample_batch, class_names,
                model_name, epoch, out_dir):
    if target_layer is None:
        return
    try:
        imgs, labels = sample_batch
        imgs_dev = imgs[:4].to(DEVICE)

        cam = GradCAM(model=model, target_layers=[target_layer])
        targets = [ClassifierOutputTarget(int(labels[i])) for i in range(4)]
        grayscale_cams = cam(input_tensor=imgs_dev, targets=targets)

        fig, axes = plt.subplots(2, 4, figsize=(16, 8))
        for i in range(4):
            img_np = imgs[i].permute(1, 2, 0).numpy()
            img_np = (img_np * np.array(STD) + np.array(MEAN)).clip(0, 1)

            axes[0, i].imshow(img_np)
            axes[0, i].set_title(f"Input: {class_names[labels[i]]}", fontsize=8)
            axes[0, i].axis("off")

            cam_img = show_cam_on_image(img_np.astype(np.float32),
                                        grayscale_cams[i], use_rgb=True)
            axes[1, i].imshow(cam_img)
            axes[1, i].set_title("Grad-CAM", fontsize=8)
            axes[1, i].axis("off")

        plt.suptitle(f"Grad-CAM – {model_name} – Epoch {epoch}")
        plt.tight_layout()
        save_path = out_dir / f"{model_name}_gradcam_ep{epoch:03d}.png"
        plt.savefig(save_path, dpi=120)
        plt.close()
        print(f"[GradCAM] {model_name} ep{epoch} → {save_path}")
    except Exception as e:
        tqdm.write(f" ⚠  [GradCAM] {model_name} ep{epoch} failed: {e}")

# ═══════════════════════════════════════════════════════════════════════════
# LIME
# ═══════════════════════════════════════════════════════════════════════════

def run_lime(model, sample_img_np, true_label, class_names,
             model_name, epoch, out_dir):
    """sample_img_np: HxWxC float32 in [0,1], already de-normalised"""
    try:
        val_tf = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ])

        def predict_fn(imgs_np):
            # imgs_np: N x H x W x C, uint8 or float
            batch = torch.stack([
                val_tf(img.astype(np.float32)
                       if img.dtype != np.float32 else img)
                for img in imgs_np
            ]).to(DEVICE)
            with torch.no_grad():
                logits = model(batch)
                if isinstance(logits, tuple):
                    logits = logits[0]
            return torch.softmax(logits, dim=1).cpu().numpy()

        explainer = lime_image.LimeImageExplainer()
        explanation = explainer.explain_instance(
            (sample_img_np * 255).astype(np.uint8),
            predict_fn,
            top_labels=3, hide_color=0, num_samples=500
        )
        temp, mask = explanation.get_image_and_mask(
            explanation.top_labels[0], positive_only=True,
            num_features=5, hide_rest=False
        )
        img_boundary = mark_boundaries(temp / 255.0, mask)

        plt.figure(figsize=(6, 5))
        plt.imshow(img_boundary)
        plt.title(f"LIME – {model_name} – Epoch:{epoch} – {class_names[true_label]}")
        plt.axis("off")
        save_path = out_dir / f"{model_name}_lime_ep{epoch:03d}.png"
        plt.savefig(save_path, dpi=120, bbox_inches="tight")
        plt.close()
        print(f"[LIME] {model_name} ep{epoch} → {save_path}")
    except Exception as e:
        tqdm.write(f" ⚠  [LIME] {model_name} ep{epoch} failed: {e}")

# ═══════════════════════════════════════════════════════════════════════════
# SHAP
# ═══════════════════════════════════════════════════════════════════════════

def run_shap(model, background_batch, sample_batch, class_names,
             model_name, epoch, out_dir):
    """
    SHAP via GradientExplainer using pure numpy predict function.
    Computes attribution maps for the top predicted class per image.
    Works with any model regardless of number of classes.
    """
    try:
        model.eval()

        # Normalisation transform for SHAP predict_fn inputs
        norm_tf = transforms.Normalize(MEAN, STD)

        # ── predict function: numpy (N,H,W,C) uint8 → numpy (N, num_classes)
        def predict_fn(imgs_np):
            tensors = []
            for img in imgs_np:
                t = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
                tensors.append(norm_tf(t))
            batch = torch.stack(tensors).to(DEVICE)
            with torch.no_grad():
                out = model(batch)
                if isinstance(out, tuple):
                    out = out[0]
            probs = torch.softmax(out, dim=1).cpu().numpy()
            return probs

        # De-normalise images for SHAP (expects uint8 HxWxC)
        def to_uint8(tensor_batch):
            imgs = tensor_batch.cpu().permute(0, 2, 3, 1).numpy()
            imgs = (imgs * np.array(STD) + np.array(MEAN)).clip(0, 1)
            return (imgs * 255).astype(np.uint8)

        test_imgs  = sample_batch[0][:4]
        test_uint8 = to_uint8(test_imgs)            # (4, H, W, 3)
        bg_uint8   = to_uint8(sample_batch[0][:16]) # (16, H, W, 3) background

        # Get top predicted class per image
        with torch.no_grad():
            out = model(test_imgs.to(DEVICE))
            if isinstance(out, tuple):
                out = out[0]
            top_classes = out.argmax(dim=1).cpu().numpy()

        # ── Use PartitionExplainer (image-native, no class-indexing issues)
        masker    = shap.maskers.Image("inpaint_telea", test_uint8[0].shape)
        explainer = shap.Explainer(predict_fn, masker,
                                   output_names=class_names)

        # Explain top-1 class per image
        shap_values = explainer(
            test_uint8,
            max_evals=200,        # keep fast; increase for more accuracy
            batch_size=16,
            outputs=shap.Explanation.argsort.flip[:1]
        )

        fig, axes = plt.subplots(2, 4, figsize=(16, 8))
        for i in range(4):
            cls_idx = int(top_classes[i])
            # shap_values.values shape: (N, H, W, C, num_outputs)
            sv_img = np.abs(shap_values.values[i, :, :, :, 0]).mean(axis=-1)

            axes[0, i].imshow(test_uint8[i])
            axes[0, i].set_title(f"Pred: {class_names[cls_idx]}", fontsize=8)
            axes[0, i].axis("off")

            axes[1, i].imshow(sv_img, cmap="hot")
            axes[1, i].set_title("SHAP", fontsize=8)
            axes[1, i].axis("off")

        plt.suptitle(f"SHAP – {model_name} – Epoch {epoch}")
        plt.tight_layout()
        save_path = out_dir / f"{model_name}_shap_ep{epoch:03d}.png"
        plt.savefig(save_path, dpi=120)
        plt.close()
        print(f"[SHAP] {model_name} ep{epoch} → {save_path}")
    except Exception as e:
        tqdm.write(f" ⚠  [SHAP] {model_name} ep{epoch} failed: {e}")

# ═══════════════════════════════════════════════════════════════════════════
# XAI ENSEMBLE  (GradCAM + SHAP + LIME)
# ═══════════════════════════════════════════════════════════════════════════

def run_xai_ensemble(model, target_layer,
                            sample_batch, class_names,
                            model_name, epoch, out_dir):

    try:
        model.eval()
        imgs, labels = sample_batch

        # Use first image for ensemble visualization
        img_tensor = imgs[0].unsqueeze(0).to(DEVICE)
        true_label = int(labels[0])

        # ─────────────────────────────
        # GradCAM
        	# ─────────────────────────────
        cam = GradCAM(model=model, target_layers=[target_layer])
        targets = [ClassifierOutputTarget(true_label)]
        grayscale_cam = cam(input_tensor=img_tensor, targets=targets)[0]

        gradcam_map = grayscale_cam

        # ─────────────────────────────
        # SHAP
        	# ─────────────────────────────
        norm_tf = transforms.Normalize(MEAN, STD)

        def predict_fn(imgs_np):
            tensors = []
            for img in imgs_np:
                t = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
                tensors.append(norm_tf(t))
            batch = torch.stack(tensors).to(DEVICE)
            with torch.no_grad():
                out = model(batch)
                if isinstance(out, tuple):
                    out = out[0]
            return torch.softmax(out, dim=1).cpu().numpy()

        img_np = imgs[0].permute(1, 2, 0).cpu().numpy()
        img_np = (img_np * np.array(STD) + np.array(MEAN)).clip(0, 1)
        img_uint8 = (img_np * 255).astype(np.uint8)

        masker = shap.maskers.Image("inpaint_telea", img_uint8.shape)
        explainer = shap.Explainer(predict_fn, masker)

        shap_values = explainer(
            img_uint8[np.newaxis, ...],
            max_evals=200,
            outputs=shap.Explanation.argsort.flip[:1]
        )

        shap_map = np.abs(shap_values.values[0, :, :, :, 0]).mean(axis=-1)

        # ─────────────────────────────
        #  LIME
        	# ─────────────────────────────
        val_tf = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ])

        def lime_predict(imgs_np):
            batch = torch.stack([
                val_tf(img.astype(np.float32))
                for img in imgs_np
            ]).to(DEVICE)
            with torch.no_grad():
                logits = model(batch)
                if isinstance(logits, tuple):
                    logits = logits[0]
            return torch.softmax(logits, dim=1).cpu().numpy()

        explainer_lime = lime_image.LimeImageExplainer()
        explanation = explainer_lime.explain_instance(
            img_uint8,
            lime_predict,
            top_labels=1,
            num_samples=300
        )

        _, lime_mask = explanation.get_image_and_mask(
            explanation.top_labels[0],
            positive_only=True,
            num_features=5,
            hide_rest=False
        )

        lime_map = lime_mask.astype(np.float32)

        # ─────────────────────────────
        # Normalize all maps
        # ─────────────────────────────
        def normalize(x):
            return (x - x.min()) / (x.max() - x.min() + 1e-8)

        gradcam_norm = normalize(gradcam_map)
        shap_norm    = normalize(shap_map)
        lime_norm    = normalize(lime_map)

        # Resize if needed (safety)
        if shap_norm.shape != gradcam_norm.shape:
            shap_norm = cv2.resize(shap_norm,
                                   (gradcam_norm.shape[1],
                                    gradcam_norm.shape[0]))
        if lime_norm.shape != gradcam_norm.shape:
            lime_norm = cv2.resize(lime_norm,
                                   (gradcam_norm.shape[1],
                                    gradcam_norm.shape[0]))

        # ─────────────────────────────
        # Ensemble
        # ─────────────────────────────
        ensemble_map = (gradcam_norm + shap_norm + lime_norm) / 3.0

        # ─────────────────────────────
        # Visualization
        # ─────────────────────────────
        plt.figure(figsize=(6, 5))
        plt.imshow(img_np)
        plt.imshow(ensemble_map, cmap="jet", alpha=0.5)
        plt.title(f"XAI Ensemble – {model_name} – Epoch {epoch}")
        plt.axis("off")

        save_path = out_dir / f"{model_name}_xai_ep{epoch:03d}.png"
        plt.savefig(save_path, dpi=120, bbox_inches="tight")
        plt.close()

        print(f"[XAI Ensemble] {model_name} ep{epoch} → {save_path}")

    except Exception as e:
        tqdm.write(f" ⚠  [XAI Ensemble] failed: {e}")

# ═══════════════════════════════════════════════════════════════════════════
# MAIN PYTORCH TRAINING PIPELINE
# ═══════════════════════════════════════════════════════════════════════════

def train_pytorch_model(model_name: str, builder_fn,
                        train_loader, test_loader,
                        class_names: list, out_dir: Path):
    num_classes = len(class_names)
    model, img_size, target_layer = builder_fn(num_classes)
    model = model.to(DEVICE)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    is_inception = (model_name == "InceptionV3")

    best_train_loss = float("inf")
    best_epoch      = 1
    best_weights    = copy.deepcopy(model.state_dict())
    history         = dict(train_loss=[], train_acc=[])
    start_epoch     = 1

    # ── Resume from checkpoint if one exists ───────────────────────────
    resume_path = out_dir / f"{model_name}_resume.pth"
    if resume_path.exists():
        tqdm.write(f" ↻  [{model_name}] Resume checkpoint found — loading {resume_path}")
        ckpt = torch.load(resume_path, map_location=DEVICE)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        history         = ckpt["history"]
        best_train_loss = ckpt["best_train_loss"]
        best_epoch      = ckpt["best_epoch"]
        best_weights    = ckpt["best_weights"]
        start_epoch     = ckpt["epoch"] + 1
        tqdm.write(
            f" ↻  [{model_name}] Resuming from epoch {start_epoch}/{EPOCHS} | "
            f"best so far: ep{best_epoch} (loss={best_train_loss:.4f})"
        )
    else:
        tqdm.write(f" ▷  [{model_name}] No resume checkpoint found — starting fresh")

    # Fixed sample batches for XAI (grabbed once from train set)
    xai_sample = next(iter(train_loader))
    xai_bg     = next(iter(train_loader))

    # Pre-compute de-normalised PIL image for LIME
    def get_lime_img(batch):
        img_t  = batch[0][0]
        img_np = img_t.permute(1, 2, 0).numpy()
        img_np = (img_np * np.array(STD) + np.array(MEAN)).clip(0, 1)
        return img_np.astype(np.float32), int(batch[1][0])

    print(f"\n{'─'*60}")
    print(f" ▶  Starting {model_name}  "
          f"[{EPOCHS} epochs | lr={LR} | batch={BATCH_SIZE} | device={DEVICE}]")
    if start_epoch > 1:
        print(f" ↻  Resuming from epoch {start_epoch}/{EPOCHS}")
    print(f"{'─'*60}")

    epoch_bar = tqdm(range(start_epoch, EPOCHS + 1), desc=f"  {model_name}",
                     unit="ep", dynamic_ncols=True,
                     initial=start_epoch - 1, total=EPOCHS)

    epoch_times = history.get("epoch_times", [])   # restored on resume

    for epoch in epoch_bar:
        epoch_start = time.time()
        t_loss, t_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, is_inception,
            desc=f"  Ep {epoch:03d} batches")
        scheduler.step()
        epoch_times.append(time.time() - epoch_start)

        history["train_loss"].append(t_loss)
        history["train_acc"].append(t_acc)
        history["epoch_times"] = epoch_times

        # Live stats on the epoch progress bar
        avg_ep_time = sum(epoch_times) / len(epoch_times)
        epoch_bar.set_postfix(
            t_loss=f"{t_loss:.4f}", t_acc=f"{t_acc:.4f}",
            best=f"ep{best_epoch}(loss={best_train_loss:.4f})",
            avg_t=f"{avg_ep_time:.1f}s"
        )

        # ── Save best weights (lowest training loss) ────────────────────
        if t_loss < best_train_loss:
            prev_best       = best_train_loss
            best_train_loss = t_loss
            best_epoch      = epoch
            best_weights    = copy.deepcopy(model.state_dict())
            torch.save({"epoch": epoch,
                        "model_state_dict": best_weights,
                        "train_loss": best_train_loss,
                        "history": history},
                       out_dir / f"{model_name}_best.pth")
            tqdm.write(
                f" ✔  [{model_name}] New best at epoch {epoch:03d} — "
                f"train_loss {prev_best:.4f} → {best_train_loss:.4f}  (saved)"
            )

        # ── Save resume checkpoint every epoch ──────────────────────────
        torch.save({
            "epoch"               : epoch,
            "model_state_dict"    : model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "history"             : history,
            "best_train_loss"     : best_train_loss,
            "best_epoch"          : best_epoch,
            "best_weights"        : best_weights,
        }, resume_path)

        # ── Milestone log + XAI every XAI_INTERVAL epochs ──────────────
        if epoch % XAI_INTERVAL == 0:
            tqdm.write(
                f" ◉  [{model_name}] Checkpoint reached — "
                f"epoch {epoch}/{EPOCHS} | "
                f"train_loss={t_loss:.4f} | best=ep{best_epoch}(loss={best_train_loss:.4f})"
            )
            xai_dir = make_dir(out_dir, "xai")
            model.eval()
            # Save acc/loss snapshot so progress is never lost on interruption
            plot_acc_loss(history, model_name, out_dir)
            run_gradcam(model, target_layer, xai_sample,
                        class_names, model_name, epoch, xai_dir)
            lime_img_np, lime_true = get_lime_img(xai_sample)
            run_lime(model, lime_img_np, lime_true,
                     class_names, model_name, epoch, xai_dir)
            run_shap(model, xai_bg, xai_sample,
                     class_names, model_name, epoch, xai_dir)
            run_xai_ensemble(model, target_layer, xai_sample,
                             class_names, model_name, epoch, xai_dir)
            model.train()  # restore train mode after XAI

    # ── Training complete — clean up resume checkpoint ──────────────────
    avg_epoch_time = sum(epoch_times) / len(epoch_times) if epoch_times else 0.0
    total_time     = sum(epoch_times)
    tqdm.write(
        f"\n ■  [{model_name}] Training complete — "
        f"Best epoch: {best_epoch} | Best train loss: {best_train_loss:.4f} | "
        f"Avg epoch time: {avg_epoch_time:.1f}s | Total: {total_time/60:.1f}min"
    )
    if resume_path.exists():
        resume_path.unlink()
        tqdm.write(f" ✗  [{model_name}] Resume checkpoint removed (training finished)")

    # Reload best weights for final evaluation on held-out test set
    model.load_state_dict(best_weights)
    _, final_preds, final_labels = eval_model(model, test_loader)
    metrics = compute_metrics(final_preds, final_labels, class_names)

    # Plots
    plot_acc_loss(history, model_name, out_dir)
    plot_confusion_matrix(final_preds, final_labels,
                          class_names, model_name, out_dir)

    return dict(
        best_epoch=best_epoch,
        best_train_loss=best_train_loss,
        avg_epoch_time_s=round(avg_epoch_time, 2),
        total_train_time_s=round(total_time, 2),
        metrics=metrics,
        all_preds=final_preds,
        all_labels=final_labels,
    )

# ═══════════════════════════════════════════════════════════════════════════
# YOLOV8-cls PIPELINE
# ═══════════════════════════════════════════════════════════════════════════

def train_yolov8(dataset_dir: Path, class_names: list, out_dir: Path,
                  img_size: int = None, run_name: str = "YOLOv8_cls"):
    """
    YOLOv8-cls expects the dataset in ImageFolder layout:
        dataset/
          train/<class>/*.jpg
          val/<class>/*.jpg
    We build a symlink-based split under a temp folder, train with YOLO API,
    then extract metrics from the results CSV Ultralytics generates.

    img_size: override image size (defaults to STD_IMG_SIZE=224)
    run_name: folder name for outputs (e.g. "YOLOv8_cls" or "YOLOv8_cls_scaled")
    """
    import shutil, tempfile

    if not YOLO_AVAILABLE:
        print("[YOLOv8] Skipped – ultralytics not installed.")
        return None

    if img_size is None:
        img_size = STD_IMG_SIZE

    # Batch size: use smaller batch for larger images to avoid OOM
    yolo_batch = SCALED_BATCH_SIZE if img_size > STD_IMG_SIZE else BATCH_SIZE

    # --- Build a proper train/val split folder ---
    tmp_data = Path(tempfile.mkdtemp()) / "yolo_cls_data"
    print(f"[{run_name}] Preparing dataset at {tmp_data} …")

    full_ds = datasets.ImageFolder(root=str(dataset_dir))
    n_train = int(len(full_ds) * TRAIN_RATIO)
    n_val   = len(full_ds) - n_train
    train_sub, val_sub = random_split(
        full_ds, [n_train, n_val],
        generator=torch.Generator().manual_seed(SEED)
    )

    for split_name, subset in [("train", train_sub), ("val", val_sub)]:
        for idx in range(len(subset)):
            orig_idx       = subset.indices[idx]
            src_path, lbl  = full_ds.samples[orig_idx]
            cls_name       = class_names[lbl]
            dst_dir        = tmp_data / split_name / cls_name
            dst_dir.mkdir(parents=True, exist_ok=True)
            dst_path       = dst_dir / Path(src_path).name
            if not dst_path.exists():
                shutil.copy2(src_path, dst_path)

    model = YOLO("yolov8n-cls.pt")   # nano cls head
    yolo_train_start = time.time()
    results = model.train(
        data=str(tmp_data),
        epochs=EPOCHS,
        imgsz=img_size,
        batch=yolo_batch,
        lr0=LR,
        amp=True,              # fp16 mixed precision (Ultralytics handles it)
        project=str(out_dir),
        name=run_name,
        save_period=1,
        exist_ok=True,
        verbose=False,
    )
    yolo_total_time   = time.time() - yolo_train_start
    yolo_avg_ep_time  = yolo_total_time / EPOCHS
    print(f"  ■  [{run_name}] Training complete — "
          f"Avg epoch time: {yolo_avg_ep_time:.1f}s | "
          f"Total: {yolo_total_time/60:.1f}min")

    # --- Parse YOLO metrics CSV ---
    csv_candidates = [
        out_dir / run_name / "results.csv",
        Path("runs") / "classify" / run_name / "results.csv",
        Path.home() / "runs" / "classify" / run_name / "results.csv",
    ]
    if hasattr(results, "save_dir"):
        csv_candidates.insert(0, Path(results.save_dir) / "results.csv")

    csv_results = None
    for p in csv_candidates:
        if p.exists():
            csv_results = p
            print(f"[YOLOv8] Found results.csv at: {csv_results}")
            break

    best_val_acc, best_epoch = -1.0, 1

    if csv_results and csv_results.exists():
        import csv as _csv
        with open(csv_results) as f:
            reader = _csv.DictReader(f)
            for i, row in enumerate(reader, 1):
                # YOLO saves metrics/accuracy_top1
                key = [k for k in row if "accuracy_top1" in k.lower()]
                if key:
                    acc = float(row[key[0]].strip())
                    if acc > best_val_acc:
                        best_val_acc = acc
                        best_epoch   = i

    # --- Final inference pass for sklearn metrics ---
    # Ultralytics sometimes ignores project= and saves to runs/classify/
    candidate_paths = [
        out_dir / run_name / "weights" / "best.pt",
        Path("runs") / "classify" / run_name / "weights" / "best.pt",
        Path.home() / "runs" / "classify" / run_name / "weights" / "best.pt",
    ]
    if hasattr(results, "save_dir"):
        candidate_paths.insert(0, Path(results.save_dir) / "weights" / "best.pt")

    best_ckpt = None
    for p in candidate_paths:
        if p.exists():
            best_ckpt = p
            print(f"[{run_name}] Found best.pt at: {best_ckpt}")
            break

    if best_ckpt is None:
        import glob
        matches = glob.glob(
            str(Path.home() / "**" / run_name / "weights" / "best.pt"),
            recursive=True)
        if matches:
            best_ckpt = Path(matches[0])
            print(f"[{run_name}] Found best.pt via search: {best_ckpt}")
        else:
            print(f"[{run_name}] ⚠ Could not find best.pt — skipping inference")
            shutil.rmtree(tmp_data, ignore_errors=True)
            return None

    best_model_yolo = YOLO(str(best_ckpt))

    val_samples, val_labels_gt = [], []
    val_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
    ])
    full_ds2 = datasets.ImageFolder(root=str(dataset_dir), transform=val_tf)
    _, val_sub2 = random_split(
        full_ds2, [n_train, n_val],
        generator=torch.Generator().manual_seed(SEED)
    )

    all_preds, all_labels_list = [], []
    loader_tmp = DataLoader(val_sub2, batch_size=BATCH_SIZE, shuffle=False,
                            num_workers=NUM_WORKERS)
    for imgs, lbls in loader_tmp:
        # YOLO predict expects PIL / numpy; convert tensor → numpy uint8
        for i in range(imgs.size(0)):
            np_img = (imgs[i].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
            res    = best_model_yolo.predict(np_img, verbose=False)
            pred_cls = int(res[0].probs.top1)
            all_preds.append(pred_cls)
            all_labels_list.append(int(lbls[i]))

    metrics = compute_metrics(all_preds, all_labels_list, class_names)

    plot_confusion_matrix(all_preds, all_labels_list,
                          class_names, run_name, out_dir)

    # Plot from YOLO CSV
    if csv_results and csv_results.exists():
        import pandas as pd
        df = pd.read_csv(csv_results)
        df.columns = [c.strip() for c in df.columns]
        acc_col  = [c for c in df.columns if "accuracy_top1" in c.lower()]

        if acc_col:
            plt.figure(figsize=(8, 4))
            plt.plot(df.index + 1, df[acc_col[0]], marker="o", ms=3)
            plt.title(f"{run_name} – Val Top-1 Accuracy")
            plt.xlabel("Epoch"); plt.ylabel("Accuracy")
            plt.grid(alpha=0.3)
            plt.tight_layout()
            plt.savefig(out_dir / f"{run_name}_accuracy.png", dpi=150)
            plt.close()

    shutil.rmtree(tmp_data, ignore_errors=True)

    return dict(
        best_epoch=best_epoch,
        best_val_acc=best_val_acc,
        avg_epoch_time_s=round(yolo_avg_ep_time, 2),
        total_train_time_s=round(yolo_total_time, 2),
        metrics=metrics,
        all_preds=all_preds,
        all_labels=all_labels_list,
    )


# ═══════════════════════════════════════════════════════════════════════════
# HIGH-RESOLUTION TRAINING PIPELINE  (1024×1024, fp16 mixed precision)
# ═══════════════════════════════════════════════════════════════════════════

def load_scaled_datasets(dataset_dir: Path):
    """
    Same 80/20 reproducible split as the standard pipeline but resized to
    SCALED_IMG_SIZE with a smaller batch size to stay within GPU memory.
    Uses the same SEED so train/test images are identical to Experiment 1.
    """
    train_tf = transforms.Compose([
        transforms.Resize((SCALED_IMG_SIZE + 64, SCALED_IMG_SIZE + 64)),
        transforms.RandomCrop(SCALED_IMG_SIZE),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ColorJitter(brightness=0.3, contrast=0.3,
                               saturation=0.2, hue=0.1),
        transforms.RandomRotation(20),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    test_tf = transforms.Compose([
        transforms.Resize((SCALED_IMG_SIZE, SCALED_IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])

    full_ds     = datasets.ImageFolder(root=str(dataset_dir), transform=None)
    class_names = full_ds.classes
    num_classes = len(class_names)
    n_train     = int(len(full_ds) * TRAIN_RATIO)
    n_test      = len(full_ds) - n_train

    train_subset, test_subset = random_split(
        full_ds, [n_train, n_test],
        generator=torch.Generator().manual_seed(SEED)
    )

    class SubsetWithTransform(torch.utils.data.Dataset):
        def __init__(self, subset, transform):
            self.subset    = subset
            self.transform = transform
        def __len__(self):
            return len(self.subset)
        def __getitem__(self, idx):
            img, label = self.subset[idx]
            if self.transform:
                img = self.transform(img)
            return img, label

    train_ds = SubsetWithTransform(train_subset, train_tf)
    test_ds  = SubsetWithTransform(test_subset,  test_tf)

    pin = (NUM_WORKERS > 0 and DEVICE.type == "cuda")
    train_loader = DataLoader(train_ds, batch_size=SCALED_BATCH_SIZE,
                              shuffle=True,  num_workers=NUM_WORKERS,
                              pin_memory=pin)
    test_loader  = DataLoader(test_ds,  batch_size=SCALED_BATCH_SIZE,
                              shuffle=False, num_workers=NUM_WORKERS,
                              pin_memory=pin)

    print(f"[Scaled Dataset] {len(full_ds)} total | {n_train} train | "
          f"{n_test} test | img_size={SCALED_IMG_SIZE} | "
          f"batch={SCALED_BATCH_SIZE} | fp16=True")
    return train_loader, test_loader, class_names, num_classes


def train_scaled_model(model_name: str, builder_fn,
                      train_loader, test_loader,
                      class_names: list, out_dir: Path):
    """
    Trains a model at SCALED_IMG_SIZE using PyTorch AMP (fp16) to halve
    VRAM usage. Architecture and hyperparameters are otherwise identical
    to the standard pipeline for a fair resolution comparison.
    """
    num_classes = len(class_names)

    # Build model — InceptionV3 requires aux_logits=True during weight
    # loading (torchvision constraint), then we disable the aux branch
    # AFTER loading by setting the flag to False. This avoids both the
    # ValueError and the auxiliary head size mismatch at 1024×1024.
    if model_name == "InceptionV3":
        m = models.inception_v3(
            weights=models.Inception_V3_Weights.DEFAULT,
            aux_logits=True)
        m.AuxLogits.fc = nn.Linear(768, num_classes)
        m.fc = nn.Linear(2048, num_classes)
        m.aux_logits = False   # disable aux loss after weight loading
        target_layer = m.Mixed_7c
    else:
        m, _, target_layer = builder_fn(num_classes)

    model = m.to(DEVICE)

    criterion  = nn.CrossEntropyLoss()
    optimizer  = optim.Adam(model.parameters(), lr=LR)
    scheduler  = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    scaler     = torch.cuda.amp.GradScaler()   # fp16 loss scaler

    best_train_loss = float("inf")
    best_epoch      = 1
    best_weights    = copy.deepcopy(model.state_dict())
    history         = dict(train_loss=[], train_acc=[])
    start_epoch     = 1

    # ── Resume checkpoint ──────────────────────────────────────────────
    resume_path = out_dir / f"{model_name}_scaled_resume.pth"
    if resume_path.exists():
        tqdm.write(f"  ↻  [{model_name}-scaled] Resuming from {resume_path}")
        ckpt = torch.load(resume_path, map_location=DEVICE)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        scaler.load_state_dict(ckpt["scaler_state_dict"])
        history         = ckpt["history"]
        best_train_loss = ckpt["best_train_loss"]
        best_epoch      = ckpt["best_epoch"]
        best_weights    = ckpt["best_weights"]
        start_epoch     = ckpt["epoch"] + 1
        tqdm.write(
            f"  ↻  [{model_name}-scaled] Resuming from epoch "
            f"{start_epoch}/{EPOCHS} | best so far: "
            f"ep{best_epoch} (loss={best_train_loss:.4f})"
        )
    else:
        tqdm.write(f" ▷  [{model_name}-scaled] Starting fresh")

    # Fixed XAI sample batches
    xai_sample = next(iter(train_loader))
    xai_bg     = next(iter(train_loader))

    def get_lime_img(batch):
        img_t  = batch[0][0]
        img_np = img_t.permute(1, 2, 0).numpy()
        img_np = (img_np * np.array(STD) + np.array(MEAN)).clip(0, 1)
        return img_np.astype(np.float32), int(batch[1][0])

    print(f"\n{'─'*60}")
    print(f" ▶  Starting {model_name}-scaled  "
          f"[{EPOCHS} epochs | lr={LR} | batch={SCALED_BATCH_SIZE} | "
          f"img={SCALED_IMG_SIZE} | fp16 | device={DEVICE}]")
    print(f"{'─'*60}")

    epoch_bar  = tqdm(range(start_epoch, EPOCHS + 1),
                      desc=f"  {model_name}-scaled", unit="ep",
                      dynamic_ncols=True,
                      initial=start_epoch - 1, total=EPOCHS)
    epoch_times = history.get("epoch_times", [])

    for epoch in epoch_bar:
        epoch_start = time.time()

        # ── fp16 training epoch ─────────────────────────────────────────
        model.train()
        running_loss, correct, total = 0.0, 0, 0
        batch_bar = tqdm(train_loader, desc=f"  Ep {epoch:03d} batches",
                         leave=False, unit="batch", dynamic_ncols=True)

        for imgs, labels in batch_bar:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()

            with torch.cuda.amp.autocast():   # fp16 forward pass
                outputs = model(imgs)
                if isinstance(outputs, tuple):
                    outputs = outputs[0]
                loss = criterion(outputs, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item() * imgs.size(0)
            _, preds = outputs.max(1)
            correct  += preds.eq(labels).sum().item()
            total    += labels.size(0)
            batch_bar.set_postfix(
                loss=f"{running_loss/total:.4f}",
                acc=f"{correct/total:.4f}")

        scheduler.step()
        t_loss = running_loss / total
        t_acc  = correct / total
        epoch_times.append(time.time() - epoch_start)

        history["train_loss"].append(t_loss)
        history["train_acc"].append(t_acc)
        history["epoch_times"] = epoch_times

        avg_ep_time = sum(epoch_times) / len(epoch_times)
        epoch_bar.set_postfix(
            t_loss=f"{t_loss:.4f}", t_acc=f"{t_acc:.4f}",
            best=f"ep{best_epoch}(loss={best_train_loss:.4f})",
            avg_t=f"{avg_ep_time:.1f}s"
        )

        # ── Save best weights ───────────────────────────────────────────
        if t_loss < best_train_loss:
            prev_best       = best_train_loss
            best_train_loss = t_loss
            best_epoch      = epoch
            best_weights    = copy.deepcopy(model.state_dict())
            torch.save({"epoch": epoch,
                        "model_state_dict": best_weights,
                        "train_loss": best_train_loss,
                        "history": history},
                       out_dir / f"{model_name}_scaled_best.pth")
            tqdm.write(
                f"  ✔  [{model_name}-scaled] New best ep{epoch:03d} — "
                f"loss {prev_best:.4f} → {best_train_loss:.4f}  (saved)"
            )

        # ── Save resume checkpoint ──────────────────────────────────────
        torch.save({
            "epoch"               : epoch,
            "model_state_dict"    : model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict"   : scaler.state_dict(),
            "history"             : history,
            "best_train_loss"     : best_train_loss,
            "best_epoch"          : best_epoch,
            "best_weights"        : best_weights,
        }, resume_path)

        # ── XAI + graph snapshot every XAI_INTERVAL epochs ─────────────
        if epoch % XAI_INTERVAL == 0:
            tqdm.write(
                f" ◉  [{model_name}-scaled] Epoch {epoch}/{EPOCHS} | "
                f"loss={t_loss:.4f} | best=ep{best_epoch}"
                f"(loss={best_train_loss:.4f})"
            )
            xai_dir = make_dir(out_dir, "xai_scaled")
            model.eval()
            plot_acc_loss(history, f"{model_name}_scaled", out_dir)
            run_gradcam(model, target_layer, xai_sample,
                        class_names, f"{model_name}_scaled", epoch, xai_dir)
            lime_img_np, lime_true = get_lime_img(xai_sample)
            run_lime(model, lime_img_np, lime_true,
                     class_names, f"{model_name}_scaled", epoch, xai_dir)
            run_shap(model, xai_bg, xai_sample,
                     class_names, f"{model_name}_scaled", epoch, xai_dir)
            run_xai_ensemble(model, target_layer, xai_sample,
                             class_names, f"{model_name}_scaled",
                             epoch, xai_dir)
            model.train()

    # ── Training complete ───────────────────────────────────────────────
    avg_epoch_time = sum(epoch_times) / len(epoch_times) if epoch_times else 0.0
    total_time     = sum(epoch_times)
    tqdm.write(
        f"\n ■  [{model_name}-scaled] Training complete — "
        f"Best epoch: {best_epoch} | Best loss: {best_train_loss:.4f} | "
        f"Avg epoch time: {avg_epoch_time:.1f}s | "
        f"Total: {total_time/60:.1f}min"
    )
    if resume_path.exists():
        resume_path.unlink()
        tqdm.write(f"  ✗  [{model_name}-scaled] Resume checkpoint removed")

    # ── Final evaluation ────────────────────────────────────────────────
    model.load_state_dict(best_weights)
    _, final_preds, final_labels = eval_model(model, test_loader)
    metrics = compute_metrics(final_preds, final_labels, class_names)

    plot_acc_loss(history, f"{model_name}_scaled", out_dir)
    plot_confusion_matrix(final_preds, final_labels,
                          class_names, f"{model_name}_scaled", out_dir)

    return dict(
        best_epoch=best_epoch,
        best_train_loss=best_train_loss,
        avg_epoch_time_s=round(avg_epoch_time, 2),
        total_train_time_s=round(total_time, 2),
        metrics=metrics,
        all_preds=final_preds,
        all_labels=final_labels,
    )


# ═══════════════════════════════════════════════════════════════════════════
# ORCHESTRATOR
# ═══════════════════════════════════════════════════════════════════════════

def main():
    seed_everything()
    print(f"[Config] Device: {DEVICE}")
    print(f"[Config] Dataset: {DATASET_DIR}")
    print(f"[Config] Output: {OUTPUT_ROOT}")

    make_dir(OUTPUT_ROOT)

    all_results = {}

    # ── PyTorch models ──────────────────────────────────────────────────
    for model_name, builder_fn in MODEL_REGISTRY.items():
        print(f"\n{'='*60}")
        print(f"  Training: {model_name}")
        print(f"{'='*60}")

        model_dir = make_dir(OUTPUT_ROOT, model_name)

        if is_completed(model_name, OUTPUT_ROOT):
            print(f" ⏭  [{model_name}] Already completed — reloading metrics")
            img_size_hint = 299 if model_name == "InceptionV3" else STD_IMG_SIZE
            res = reload_completed_result(
                model_name, builder_fn, model_dir,
                DATASET_DIR, img_size_hint, is_scaled=False)
            if res is not None:
                all_results[model_name] = res
            continue

        img_size_hint = 299 if model_name == "InceptionV3" else STD_IMG_SIZE

        train_loader, test_loader, class_names, num_classes = load_datasets(
            DATASET_DIR, img_size=img_size_hint)

        result = train_pytorch_model(
            model_name, builder_fn,
            train_loader, test_loader,
            class_names, model_dir
        )
        all_results[model_name] = result
        mark_completed(model_name, OUTPUT_ROOT)

    # ── YOLOv8-cls ─────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("  Training: YOLOv8-cls")
    print(f"{'='*60}")

    _, _, class_names, _ = load_datasets(DATASET_DIR, img_size=STD_IMG_SIZE)
    # Note: test_loader from above is not passed to YOLOv8 — it manages its own split
    if is_completed("YOLOv8_cls", OUTPUT_ROOT):
        print(" ⏭  [YOLOv8_cls] Already completed — reloading metrics")
        yolo_res = reload_yolo_result("YOLOv8_cls", OUTPUT_ROOT,
                                      DATASET_DIR, STD_IMG_SIZE)
        if yolo_res is not None:
            all_results["YOLOv8_cls"] = yolo_res
    else:
        yolo_result = train_yolov8(DATASET_DIR, class_names, OUTPUT_ROOT,
                                   img_size=STD_IMG_SIZE,
                                   run_name="YOLOv8_cls")
        if yolo_result is not None:
            all_results["YOLOv8_cls"] = yolo_result
            mark_completed("YOLOv8_cls", OUTPUT_ROOT)

    # ── YOLOv8-cls scaled (1024×1024, fp16) ────────────────────────────
    print(f"\n{'='*60}")
    print(f"  Training: YOLOv8_cls_scaled  ({SCALED_IMG_SIZE}×{SCALED_IMG_SIZE}, fp16)")
    print(f"{'='*60}")

    if is_completed("YOLOv8_cls_scaled", OUTPUT_ROOT):
        print(" ⏭  [YOLOv8_cls_scaled] Already completed — reloading metrics")
        yolo_scaled_res = reload_yolo_result("YOLOv8_cls_scaled", OUTPUT_ROOT,
                                             DATASET_DIR, SCALED_IMG_SIZE)
        if yolo_scaled_res is not None:
            all_results["YOLOv8_cls_scaled"] = yolo_scaled_res
    else:
        yolo_scaled_result = train_yolov8(DATASET_DIR, class_names, OUTPUT_ROOT,
                                          img_size=SCALED_IMG_SIZE,
                                          run_name="YOLOv8_cls_scaled")
        if yolo_scaled_result is not None:
            all_results["YOLOv8_cls_scaled"] = yolo_scaled_result
            mark_completed("YOLOv8_cls_scaled", OUTPUT_ROOT)

    # ── Scaled fp16 training (1024×1024) ─────────────────────
    print(f"\n{'='*60}")
    print(f"  SCALED TRAINING  ({SCALED_IMG_SIZE}×{SCALED_IMG_SIZE}, fp16)")
    print(f"{'='*60}")

    scaled_results = {}

    for model_name, builder_fn in MODEL_REGISTRY.items():
        scaled_key = f"{model_name}_scaled"
        print(f"\n{'='*60}")
        print(f"  [SCALED] Training: {model_name}")
        print(f"{'='*60}")
        scaled_dir = make_dir(OUTPUT_ROOT, scaled_key)

        if is_completed(scaled_key, OUTPUT_ROOT):
            print(f" ⏭  [{scaled_key}] Already completed — reloading metrics")
            res = reload_completed_result(
                model_name, builder_fn, scaled_dir,
                DATASET_DIR, SCALED_IMG_SIZE, is_scaled=True)
            if res is not None:
                scaled_results[scaled_key] = res
            continue

        train_loader_hr, test_loader_hr, class_names, _ = load_scaled_datasets(
            DATASET_DIR)

        result = train_scaled_model(
            model_name, builder_fn,
            train_loader_hr, test_loader_hr,
            class_names, scaled_dir
        )
        scaled_results[scaled_key] = result
        mark_completed(scaled_key, OUTPUT_ROOT)

    all_results.update(scaled_results)

    # ── Export CSV ──────────────────────────────────────────────────────
    export_metrics_csv(all_results, class_names, OUTPUT_ROOT)

    # ── Summary print ───────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("  FINAL SUMMARY")
    print(f"{'='*60}")
    print(f"{'Model':<28} {'Best Ep':>8} {'Best Loss':>10} "
          f"{'Mac-P':>8} {'Mac-R':>8} {'Mac-F1':>8} "
          f"{'Avg Ep(s)':>10} {'Total(min)':>11}")
    print("-" * 95)
    for mn, res in all_results.items():
        m        = res["metrics"]
        if mn.endswith("_scaled"):
            tag = " [scaled]"
        elif mn == "YOLOv8_cls_scaled":
            tag = " [scaled]"
        else:
            tag = "        "
        loss     = res.get("best_train_loss", res.get("best_val_acc", 0))
        avg_t   = res.get("avg_epoch_time_s", 0)
        total_t = res.get("total_train_time_s", 0)
        avg_t_str   = f"{avg_t:>10.1f}"   if isinstance(avg_t,   (int, float)) else f"{'N/A':>10}"
        total_t_str = f"{total_t/60:>11.1f}" if isinstance(total_t, (int, float)) else f"{'N/A':>11}"
        print(f"{mn:<28}{tag} {res['best_epoch']:>8} {loss:>10.4f} "
              f"{m['precision_macro']:>8.4f} {m['recall_macro']:>8.4f} "
              f"{m['f1_macro']:>8.4f} {avg_t_str} {total_t_str}")

    print(f"\n[Done] All outputs saved under: {OUTPUT_ROOT.resolve()}")

# ═══════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    main()
