"""Frozen real-data protocol for experiment validation; no network or model calls."""

import csv
import hashlib
import random
from collections import Counter
from pathlib import Path

from src.experiments.schemas import Dataset

WINE_SHA256 = "6be6b1203f3d51df0b553a70e57b8a723cd405683958204f96d23d7cd6aea659"
SPLIT_SEED = 20260907


def wine_dataset() -> Dataset:
    path = Path(__file__).parent / "fixtures" / "experiments" / "wine.data"
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != WINE_SHA256:
        raise ValueError("Wine source checksum changed; do not silently change the benchmark")
    groups = {0: [], 1: [], 2: []}
    for index, row in enumerate(csv.reader(raw.decode().splitlines())):
        label = int(row[0]) - 1
        groups[label].append(
            {"sample_id": f"wine-{index + 1:03d}", "features": [float(x) for x in row[1:]], "label": label}
        )
    splits = {"train": [], "validation": [], "test": []}
    rng = random.Random(SPLIT_SEED)
    for rows in groups.values():
        rng.shuffle(rows)
        train_end = int(len(rows) * 0.6)
        validation_end = train_end + int(len(rows) * 0.2)
        splits["train"].extend(rows[:train_end])
        splits["validation"].extend(rows[train_end:validation_end])
        splits["test"].extend(rows[validation_end:])
    for rows in splits.values():
        rng.shuffle(rows)
    return Dataset(
        name="UCI Wine",
        version=f"sha256:{WINE_SHA256}",
        provenance=(
            "Aeberhard, S. & Forina, M. (1992). Wine. UCI, https://doi.org/10.24432/C5PC7J, CC BY 4.0. "
            "178 chemical analyses, 13 numeric features, cultivar labels 1-3 mapped to 0-2. "
            "Feature order: alcohol, malic acid, ash, alcalinity of ash, magnesium, total phenols, "
            "flavanoids, nonflavanoid phenols, proanthocyanins, color intensity, hue, OD280/OD315, proline. "
            "Stratified approximately 60/20/20 split, random.Random(20260907). "
            "Standardization must fit on train only. Engineering benchmark, no novelty claim."
        ),
        **splits,
    )


def split_manifest(dataset: Dataset) -> dict:
    return {
        name: {
            "count": len(rows),
            "class_counts": dict(Counter(r.label for r in rows)),
            "sample_ids": [r.sample_id for r in rows],
        }
        for name in ("train", "validation", "test")
        for rows in [getattr(dataset, name)]
    }


def centroid_reference(dataset: Dataset) -> dict:
    """Fixed reference defined before any test results, fitted exclusively on train."""
    train = dataset.train
    dimensions = len(train[0].features)
    means = [sum(r.features[j] for r in train) / len(train) for j in range(dimensions)]
    scales = [
        (sum((r.features[j] - means[j]) ** 2 for r in train) / len(train)) ** 0.5 or 1.0 for j in range(dimensions)
    ]
    centers = {}
    for label in sorted({r.label for r in train}):
        members = [r for r in train if r.label == label]
        centers[label] = [
            sum((r.features[j] - means[j]) / scales[j] for r in members) / len(members) for j in range(dimensions)
        ]
    result = {}
    for name in ("validation", "test"):
        rows = getattr(dataset, name)
        predictions = [
            min(
                centers,
                key=lambda label: sum(
                    ((r.features[j] - means[j]) / scales[j] - centers[label][j]) ** 2 for j in range(dimensions)
                ),
            )
            for r in rows
        ]
        result[name] = {
            "predictions": predictions,
            "accuracy": sum(p == r.label for p, r in zip(predictions, rows, strict=True)) / len(rows),
        }
    return result
