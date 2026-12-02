"""Prepare the supplied UCI 270 archive without searching, training or scoring.

Run with python -m src.research_programs.datasets.gas_sensor_drift --archive ...
The archive is read directly: no arbitrary zip members are extracted to disk.
"""

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

from src.experiments.schemas import Dataset, Sample
from src.research_programs.schemas import ProgramRequest

ARCHIVE_NAME = "gas+sensor+array+drift+dataset+at+different+concentrations.zip"
ARCHIVE_SHA256 = "98fe3a30981a222dd4518fbcc3dddd45d5c0ce9b03ef6dc6fe5cf7a04cfbff5e"
PROTOCOL = "uci270-temporal-1to3-4to7-8to10"
SOURCE = "https://doi.org/10.24432/C5MK6M"
BATCH_COUNTS = (445, 1244, 1586, 161, 197, 2300, 3613, 294, 470, 3600)
SPLITS = {"train": (1, 2, 3), "validation": (4, 5, 6, 7), "test": (8, 9, 10)}


def parse_batch(raw: bytes, batch: int) -> list[Sample]:
    rows = []
    for number, line in enumerate(raw.decode("utf-8").splitlines(), 1):
        tokens = line.split()
        if len(tokens) != 129:
            raise ValueError(f"batch{batch} line {number}: expected a target and 128 features")
        label_text, concentration_text = tokens[0].split(";")
        label, concentration = int(label_text), float(concentration_text)
        if label not in range(1, 7) or not math.isfinite(concentration) or concentration < 0:
            raise ValueError(f"batch{batch} line {number}: invalid class/concentration")
        features = []
        for expected_index, token in enumerate(tokens[1:], 1):
            index, value = token.split(":")
            if int(index) != expected_index:
                raise ValueError(f"batch{batch} line {number}: feature indices must be 1..128 in order")
            features.append(float(value))
        rows.append(
            Sample(
                sample_id=f"uci270-b{batch:02d}-r{number:05d}",
                features=features,
                label=label - 1,
                evaluation_group=f"batch_{batch:02d}",
            )
        )
    return rows


def load_archive(path: Path) -> tuple[Dataset, dict]:
    if path.stat().st_size > 20_000_000:
        raise ValueError("Unexpected archive size")
    archive_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    if archive_hash != ARCHIVE_SHA256:
        raise ValueError("Archive checksum differs from the supplied, pinned UCI 270 release")
    batches, files = {}, {}
    with ZipFile(path) as archive:
        expected = {f"batch{i}.dat" for i in range(1, 11)}
        if set(archive.namelist()) != expected or len(archive.infolist()) != 10:
            raise ValueError("Expected exactly batch1.dat through batch10.dat")
        for batch, count in enumerate(BATCH_COUNTS, 1):
            name = f"batch{batch}.dat"
            if archive.getinfo(name).file_size > 8_000_000:
                raise ValueError(f"Unexpected uncompressed size for {name}")
            raw = archive.read(name)
            rows = parse_batch(raw, batch)
            if len(rows) != count:
                raise ValueError(f"Unexpected row count for {name}")
            batches[batch] = rows
            files[name] = {
                "sha256": hashlib.sha256(raw).hexdigest(),
                "rows": count,
                "class_counts": dict(sorted(Counter(r.label for r in rows).items())),
            }
    dataset = Dataset(
        name="UCI 270 Gas Sensor Array Drift — temporal source-only classification",
        version=f"{PROTOCOL}:sha256:{archive_hash}",
        provenance=(
            f"UCI Gas Sensor Array Drift at Different Concentrations; {SOURCE}. "
            "All 13910 measured rows and 128 sensor features, in original column order. "
            "Train batches 1-3; validation 4-7; final holdout 8-10. No random mixing or subsampling. "
            "Original numeric class IDs 1..6 mapped to 0..5; gas names are not inferred. "
            "Each sensor contributes 8 features: DR, normalized DR, three rising and three decaying EMA features. "
            "Concentration, batch and row identifiers are excluded from model inputs. "
            "Fit preprocessing and classifier using train only; no adaptation to evaluation batches. "
            "Accuracy is the selection metric; macro-F1 over all six training classes and per-batch scores "
            "are diagnostics. No automatic claim of novelty or statistical significance."
        ),
        **{split: [row for batch in ids for row in batches[batch]] for split, ids in SPLITS.items()},
    )
    manifest = {
        "protocol": PROTOCOL,
        "source": SOURCE,
        "archive_sha256": archive_hash,
        "files": files,
        "feature_count": 128,
        "total_rows": sum(BATCH_COUNTS),
        "label_mapping": {str(i): i - 1 for i in range(1, 7)},
        "splits": {
            name: {
                "batches": list(ids),
                "rows": len(getattr(dataset, name)),
                "class_counts": dict(sorted(Counter(r.label for r in getattr(dataset, name)).items())),
            }
            for name, ids in SPLITS.items()
        },
        "metrics_computed": False,
        "notes": [
            "Counts are measured from this archive; batch1 has 445 rows.",
            "Concentration remains in the original archive but is not supplied as a feature.",
            "No gas-name remapping: published descriptions and archive class counts require reconciliation.",
            "No final holdout was scored while preparing these files.",
        ],
    }
    return dataset, manifest


def mission() -> ProgramRequest:
    return ProgramRequest(
        objective="Find and test CPU-efficient source-only gas classification methods robust to temporal sensor drift.",
        literature_domain_terms=["gas sensor", "gas sensors", "electronic nose"],
        scope=(
            "Use only the registered UCI 270 temporal protocol. Search real literature and counter-search gaps; "
            "do not assume a novel gap exists. Train and fit preprocessing on batches 1-3 only. "
            "Use batches 4-7 for development, preserve batches 8-10 for one final confirmation. "
            "Python standard library, 1 CPU, 256 MB, 30 seconds per seed. "
            "Compare with standardized nearest-centroid under identical inputs; inspect per-batch accuracy "
            "and macro-F1, and runtime. Do not use concentration or evaluation-batch adaptation. "
            "Pivot hypotheses or literature questions within this scope when evidence warrants it. "
            "Record negative results and missing stronger baselines honestly."
        ),
        completion_policy="budget",
        experiments_per_question=5,
        max_stagnant_proposals=5,
        max_questions=30,
        max_experiments=150,
        max_advisor_calls=1000,
        max_days=30,
        experiment_rounds=3,
        min_improvement=0.02,
        continue_on_failure=True,
        literature_min_embedding_score=0.28,
        literature_required_supporting=1,
    )


def prepare(archive: Path, output: Path) -> dict:
    dataset, manifest = load_archive(archive)
    contents = {
        "dataset_registration.json": {"dataset": dataset.model_dump(mode="json")},
        "mission.json": mission().model_dump(mode="json"),
        "manifest.json": manifest,
    }
    serialized = {
        name: json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n" for name, value in contents.items()
    }
    for name, data in serialized.items():
        target = output / name
        if target.exists() and target.read_text(encoding="utf-8") != data:
            raise ValueError(f"Refusing to overwrite changed artifact: {target}")
    output.mkdir(parents=True, exist_ok=True)
    for name, data in serialized.items():
        (output / name).write_text(data, encoding="utf-8")
    return {
        "output": str(output),
        "files": list(contents),
        "total_rows": manifest["total_rows"],
        "splits": {name: values["rows"] for name, values in manifest["splits"].items()},
        "feature_count": 128,
        "metrics_computed": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path(ARCHIVE_NAME))
    parser.add_argument("--output", type=Path, default=Path("data/research/gas_sensor_drift"))
    args = parser.parse_args()
    print(json.dumps(prepare(args.archive, args.output), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
