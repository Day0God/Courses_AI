"""Train and evaluate two CNNs on the official CIFAR-10 split."""

import argparse
import csv
import hashlib
import json
import pickle
import random
import tarfile
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


CLASSES = ("airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")
ARCHIVE_MD5 = "c58f30108f718f92721af3b95e74349a"
MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)


def load_data(path):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "md5").hexdigest() != ARCHIVE_MD5:
            raise ValueError("CIFAR-10 archive checksum mismatch")
    with tarfile.open(path, "r:gz") as archive:
        batches = []
        for name in [f"data_batch_{i}" for i in range(1, 6)] + ["test_batch"]:
            with archive.extractfile(f"cifar-10-batches-py/{name}") as stream:
                batch = pickle.load(stream, encoding="bytes")
            batches.append((batch[b"data"].reshape(-1, 3, 32, 32), np.asarray(batch[b"labels"])))
    train_x, train_y = (np.concatenate(parts) for parts in zip(*batches[:5]))
    test_x, test_y = batches[-1]
    assert train_x.shape == (50000, 3, 32, 32) and test_x.shape == (10000, 3, 32, 32)
    assert np.all(np.bincount(train_y) == 5000) and np.all(np.bincount(test_y) == 1000)
    return train_x, train_y, test_x, test_y


def stratified_split(labels, seed):
    rng = np.random.default_rng(seed)
    groups = [rng.permutation(np.flatnonzero(labels == k)) for k in range(len(CLASSES))]
    train = np.sort(np.concatenate([g[500:] for g in groups]))
    val = np.sort(np.concatenate([g[:500] for g in groups]))
    assert len(train) == 45000 and len(val) == 5000
    assert len(np.intersect1d(train, val)) == 0
    return train, val


def conv(ch_in, ch_out, kernel=3):
    return nn.Sequential(
        nn.Conv2d(ch_in, ch_out, kernel, padding=kernel // 2, bias=False),
        nn.BatchNorm2d(ch_out),
    )


class ChannelAttention(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(width, width // 8, 1),
            nn.ReLU(),
            nn.Conv2d(width // 8, width, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.gate(x)


class Stage(nn.Module):
    def __init__(self, ch_in, ch_out, residual):
        super().__init__()
        self.body = nn.Sequential(conv(ch_in, ch_out), nn.ReLU(), conv(ch_out, ch_out))
        self.skip = conv(ch_in, ch_out, kernel=1) if residual else None
        self.attention = ChannelAttention(ch_out) if residual else nn.Identity()

    def forward(self, x):
        residual = self.attention(self.body(x))
        if self.skip is not None:
            residual = residual + self.skip(x)
        return F.relu(residual)


class Classifier(nn.Module):
    def __init__(self, residual):
        super().__init__()
        self.stem = nn.Sequential(conv(3, 32), nn.ReLU(), nn.MaxPool2d(2))
        self.stages = nn.ModuleList([
            Stage(32, 64, residual), Stage(64, 128, residual), Stage(128, 256, residual),
        ])
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.15), nn.Linear(256, 10))

    def features(self, x):
        x = self.stem(x)
        for stage in self.stages[:-1]:
            x = F.max_pool2d(stage(x), 2)
        return self.stages[-1](x)

    def forward(self, x):
        return self.head(self.features(x))


class ImageBatches:
    def __init__(self, device):
        self.mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(STD, device=device).view(1, 3, 1, 1)
        self.grid = torch.arange(32, device=device)

    def __call__(self, images, generator=None):
        if generator is not None:
            # Each image gets its own four-pixel translation and flip.
            count = len(images)
            offset = torch.randint(0, 9, (2, count, 1, 1), generator=generator, device=images.device)
            flip = torch.rand((count, 1, 1), generator=generator, device=images.device) < 0.5
            row = self.grid[None, :, None] + offset[0]
            col = torch.where(flip, 31 - self.grid, self.grid) + offset[1]
            # Reflection padding on uint8 uses manual mirrored coordinates.
            row = (row - 4).abs()
            col = (col - 4).abs()
            row = torch.minimum(row, 62 - row)
            col = torch.minimum(col, 62 - col)
            batch = torch.arange(count, device=images.device)[:, None, None]
            images = images.permute(0, 2, 3, 1)[batch, row, col].permute(0, 3, 1, 2)
        return ((images.float() / 255.0 - self.mean) / self.std).contiguous(memory_format=torch.channels_last)


@torch.inference_mode()
def evaluate(model, images, labels, batch_size, transform, indices=None):
    model.eval()
    batches = indices.split(batch_size) if indices is not None else range(0, len(labels), batch_size)
    logits = []
    targets = []
    for batch in batches:
        index = batch if indices is not None else slice(batch, batch + batch_size)
        logits.append(model(transform(images[index])).float())
        targets.append(labels[index])
    logits, targets = torch.cat(logits), torch.cat(targets)
    return {
        "loss": F.cross_entropy(logits, targets).item(),
        "accuracy": (logits.argmax(1) == targets).float().mean().item(),
        "logits": logits.cpu(),
    }


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def train(name, args, device, train_x, train_y, train_indices, val_indices, transform):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    generator = torch.Generator(device=device).manual_seed(args.seed)
    model = Classifier(name == "residual_se").to(device=device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, fused=device.type == "cuda")
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, epochs=args.epochs, steps_per_epoch=(len(train_indices) + args.batch_size - 1) // args.batch_size,
        pct_start=0.15, cycle_momentum=False,
    )
    history = []
    start = time.perf_counter()
    best = -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        indices = train_indices[torch.randperm(len(train_indices), generator=generator, device=device)]
        totals = torch.zeros(3, device=device)
        epoch_start = time.perf_counter()
        for index in indices.split(args.batch_size):
            x, y = transform(train_x[index], generator), train_y[index]
            optimizer.zero_grad(set_to_none=True)
            precision = torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()
            with precision:
                logits = model(x)
                loss = F.cross_entropy(logits, y, label_smoothing=0.05)
            loss.backward()
            optimizer.step()
            scheduler.step()
            with torch.no_grad():
                totals[0] += F.cross_entropy(logits.float(), y, reduction="sum")
                totals[1] += (logits.argmax(1) == y).sum()
                totals[2] += len(index)
        loss_sum, correct, seen = totals.tolist()
        val = evaluate(model, train_x, train_y, args.batch_size, transform, val_indices)
        row = {
            "epoch": epoch, "train_loss": loss_sum / seen, "train_accuracy": correct / seen,
            "val_loss": val["loss"], "val_accuracy": val["accuracy"],
            "lr_end": optimizer.param_groups[0]["lr"], "seconds": round(time.perf_counter() - epoch_start, 3),
        }
        history.append(row)
        write_csv(args.out / f"{name}_history.csv", history)
        print(f"{name} {epoch:02}/{args.epochs}  train {row['train_accuracy']:.2%}  val {row['val_accuracy']:.2%}  {row['seconds']:.1f}s", flush=True)
        if val["accuracy"] > best:
            best = val["accuracy"]
            best_epoch = epoch
            torch.save({"model": model.state_dict(), "epoch": epoch, "val_accuracy": best}, args.out / f"{name}.pt")
    checkpoint = torch.load(args.out / f"{name}.pt", map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model"])
    return model, {
        "best_epoch": best_epoch, "val_accuracy": best, "parameters": sum(p.numel() for p in model.parameters()),
        "train_seconds": round(time.perf_counter() - start, 2),
    }


def confusion_details(probabilities, labels):
    predicted = probabilities.argmax(1)
    matrix = np.bincount(labels * len(CLASSES) + predicted, minlength=len(CLASSES) ** 2).reshape(len(CLASSES), -1)
    return predicted, matrix


def error_examples(model, transform, test_x, images, labels, predicted, probabilities, matrix, out):
    off_diagonal = matrix.copy()
    np.fill_diagonal(off_diagonal, 0)
    pairs = sorted(np.ndindex(matrix.shape), key=lambda pair: (-off_diagonal[pair], pair))[:6]
    model.eval()
    records = []
    rgb = []
    cams = []
    for truth, guess in pairs:
        candidates = np.flatnonzero((labels == truth) & (predicted == guess))
        index = int(candidates[np.argmax(probabilities[candidates, guess])])
        x = transform(test_x[index:index + 1])
        features = model.features(x)
        scores = model.head(features)
        gradient, = torch.autograd.grad(scores[0, guess], features)
        cam = (gradient.mean(dim=(2, 3), keepdim=True) * features).sum(1, keepdim=True).relu()
        cam = F.interpolate(cam, (32, 32), mode="bilinear", align_corners=False)[0, 0].detach().cpu().numpy()
        cam = (cam - cam.min()) / max(float(cam.max() - cam.min()), 1e-9)
        rgb.append(images[index].transpose(1, 2, 0))
        cams.append(cam)
        records.append({
            "test_index": index, "true": CLASSES[truth], "predicted": CLASSES[guess],
            "predicted_probability": float(probabilities[index, guess]),
            "true_probability": float(probabilities[index, truth]), "matrix_count": int(matrix[truth, guess]),
        })
    write_csv(out / "error_samples.csv", records)
    np.savez_compressed(out / "error_images.npz", images=np.stack(rgb), cams=np.stack(cams))
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/cifar-10-python.tar.gz"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--lr", type=float, default=0.003)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = device.type == "cuda"
    print("Device:", torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU", flush=True)
    train_x, train_y, test_images, labels = load_data(args.data)
    train_indices, val_indices = stratified_split(train_y, args.seed)
    np.savez_compressed(args.out / "split_indices.npz", train=train_indices, validation=val_indices)
    train_x, train_y, train_indices, val_indices, test_x, test_y = [
        torch.as_tensor(x, device=device) for x in (train_x, train_y, train_indices, val_indices, test_images, labels)
    ]
    transform = ImageBatches(device)
    models = {}
    metrics = {
        "classes": CLASSES, "dataset_md5": ARCHIVE_MD5, "seed": args.seed, "epochs": args.epochs,
        "batch_size": args.batch_size, "peak_lr": args.lr, "split_sizes": [45000, 5000, 10000],
        "torch": str(torch.__version__), "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "train_precision": "BF16 autocast" if device.type == "cuda" else "FP32", "models": {},
    }
    for name in ("baseline", "residual_se"):
        models[name], metrics["models"][name] = train(
            name, args, device, train_x, train_y, train_indices, val_indices, transform,
        )
    selected = max(models, key=lambda n: metrics["models"][n]["val_accuracy"])
    metrics["selected_model"] = selected
    for name, model in models.items():
        evaluation = evaluate(model, test_x, test_y, args.batch_size, transform)
        probabilities = evaluation["logits"].softmax(1).numpy()
        predicted, matrix = confusion_details(probabilities, labels)
        assert matrix.sum() == 10000 and (matrix.sum(axis=1) == 1000).all()
        record = metrics["models"][name]
        record.update(test_loss=evaluation["loss"], test_accuracy=float(np.trace(matrix) / matrix.sum()))
        np.savetxt(args.out / f"{name}_confusion.csv", matrix, fmt="%d", delimiter=",",
                   header=",".join(CLASSES), comments="")
        print(f"{name} test {record['test_accuracy']:.2%}", flush=True)
        if name == selected:
            records = [
                {"class": cls, "correct": int(matrix[i, i]), "total": int(matrix[i].sum()),
                 "accuracy": float(matrix[i, i] / matrix[i].sum())}
                for i, cls in enumerate(CLASSES)
            ]
            write_csv(args.out / "class_accuracy.csv", records)
            write_csv(args.out / "test_predictions.csv", [
                {"test_index": i, "true": CLASSES[y], "predicted": CLASSES[p],
                 "confidence": float(probabilities[i, p])}
                for i, (y, p) in enumerate(zip(labels, predicted))
            ])
            metrics["errors"] = error_examples(model, transform, test_x, test_images, labels, predicted, probabilities, matrix, args.out)
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
