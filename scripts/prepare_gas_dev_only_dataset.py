"""Build development-only Gas Sensor Drift dataset strictly from raw UCI zip archive.

GUARANTEES & DISTINCTIONS:
1. Archive-level verification: The upstream zip file is streamed in chunks to verify
   its container SHA-256 (98fe3a...).
2. Holdout sample isolation: Inside the archive, batch8.dat, batch9.dat, and batch10.dat
   are NEVER decompressed, read, decoded, or parsed. No holdout sample or feature is
   ever loaded into memory.
3. Only batch1.dat through batch7.dat are decompressed and parsed for development.
4. NEVER opens, reads, or touches dataset_registration.json.
5. Artifact preservation: Refuses to overwrite existing dataset or manifest by default
   unless --force is explicitly specified.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.experiments.schemas import DevelopmentDataset, Sample  # noqa: E402

ARCHIVE_PATH = ROOT / "gas+sensor+array+drift+dataset+at+different+concentrations.zip"
EXPECTED_ARCHIVE_SHA256 = "98fe3a30981a222dd4518fbcc3dddd45d5c0ce9b03ef6dc6fe5cf7a04cfbff5e"
SOURCE_DOI = "https://doi.org/10.24432/C5MK6M"
PROTOCOL = "uci270-temporal-dev-only"

BATCH_COUNTS = {
    1: 445,
    2: 1244,
    3: 1586,
    4: 161,
    5: 197,
    6: 2300,
    7: 3613,
}
DEV_BATCHES = [1, 2, 3, 4, 5, 6, 7]
TRAIN_BATCHES = (1, 2, 3)
VAL_BATCHES = (4, 5, 6, 7)


def compute_file_sha256(path: Path) -> str:
    """Stream file in chunks to compute SHA-256 without loading entire archive into RAM."""
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def parse_batch(raw: bytes, batch: int) -> list[Sample]:
    rows: list[Sample] = []
    for number, line in enumerate(raw.decode("utf-8").splitlines(), 1):
        tokens = line.split()
        if len(tokens) != 129:
            raise ValueError(f"batch{batch} line {number}: expected 129 tokens, got {len(tokens)}")
        label_text, conc_text = tokens[0].split(";")
        label, conc = int(label_text), float(conc_text)
        if label not in range(1, 7) or not math.isfinite(conc) or conc < 0:
            raise ValueError(f"batch{batch} line {number}: invalid class/concentration")
        features: list[float] = []
        for exp_idx, token in enumerate(tokens[1:], 1):
            idx_str, val_str = token.split(":")
            if int(idx_str) != exp_idx:
                raise ValueError(f"batch{batch} line {number}: feature index mismatch")
            val = float(val_str)
            if not math.isfinite(val):
                raise ValueError(f"batch{batch} line {number}: non-finite feature value")
            features.append(val)
        rows.append(
            Sample(
                sample_id=f"uci270-b{batch:02d}-r{number:05d}",
                features=features,
                label=label - 1,
                evaluation_group=f"batch_{batch:02d}",
            )
        )
    return rows


def persist_artifacts(artifacts: dict[Path, str], *, check_only=False, force=False) -> None:
    """Validate the complete set before writing; reserve new paths exclusively.

    This is not a multi-file transaction: disk failure or process termination during
    writing can leave a partial set. Check-only must validate both files afterwards.
    """
    if check_only and force:
        raise ValueError("--check-only and --force are mutually exclusive")
    pending = []
    for path, payload in artifacts.items():
        expected = payload.encode("utf-8")
        if path.exists():
            if path.read_bytes() == expected:
                continue
            if check_only or not force:
                raise FileExistsError(f"Artifact differs: {path}")
            pending.append((path, expected, False))
        elif check_only:
            raise FileNotFoundError(f"Required artifact missing: {path}")
        else:
            pending.append((path, expected, True))
    if check_only:
        print("Dataset and manifest reproducibility verified; no files written.")
        return

    # Reserve every missing file before touching existing artifacts, so a competing
    # creator cannot be overwritten between the existence check and file creation.
    reserved = []
    try:
        with ExitStack() as stack:
            handles = {}
            for path, _, missing in pending:
                path.parent.mkdir(parents=True, exist_ok=True)
                if missing:
                    handle = stack.enter_context(path.open("xb"))
                    reserved.append((path, path.stat().st_ino))
                    handles[path] = handle
            for path, payload, missing in pending:
                handle = handles[path] if missing else stack.enter_context(path.open("wb"))
                handle.write(payload)
    except BaseException:
        for path, inode in reserved:
            if path.exists() and path.stat().st_ino == inode:
                path.unlink()
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare development-only gas dataset.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--force",
        action="store_true",
        help="Force overwrite existing dataset and manifest files.",
    )
    mode.add_argument(
        "--check-only",
        action="store_true",
        help="Only verify reproducibility against existing files without writing.",
    )
    args = parser.parse_args()

    print("=" * 80)
    print("🔍 PREPARING DEVELOPMENT-ONLY GAS SENSOR DRIFT DATASET")
    print("=" * 80)

    if not ARCHIVE_PATH.is_file():
        print(f"ERROR: Archive not found at {ARCHIVE_PATH}")
        sys.exit(1)

    # 1. Archive Container Check (Streaming)
    print(f"Upstream Archive: {ARCHIVE_PATH.name}")
    archive_hash = compute_file_sha256(ARCHIVE_PATH)
    print(f"Archive SHA256:   {archive_hash} (streamed in chunks)")
    if archive_hash != EXPECTED_ARCHIVE_SHA256:
        raise ValueError("Archive checksum mismatch!")

    # 2. Decompress and Parse ONLY Development Batches (1-7)
    batches: dict[int, list[Sample]] = {}
    batch_metadata: dict[str, dict] = {}

    with ZipFile(ARCHIVE_PATH) as z:
        for b in DEV_BATCHES:
            filename = f"batch{b}.dat"
            raw = z.read(filename)
            raw_hash = hashlib.sha256(raw).hexdigest()
            rows = parse_batch(raw, b)
            expected_count = BATCH_COUNTS[b]
            if len(rows) != expected_count:
                raise ValueError(f"{filename}: expected {expected_count} rows, got {len(rows)}")
            batches[b] = rows
            batch_metadata[filename] = {
                "sha256": raw_hash,
                "rows": len(rows),
                "classes": dict(sorted(Counter(r.label for r in rows).items())),
            }
            print(f"  ✓ Decompressed & Parsed {filename:11s} -> {len(rows):4d} samples | SHA256: {raw_hash[:16]}...")

    train_samples = [r for b in TRAIN_BATCHES for r in batches[b]]
    val_samples = [r for b in VAL_BATCHES for r in batches[b]]

    print(f"\nTotal Training Samples:   {len(train_samples):5d} (Batches {TRAIN_BATCHES})")
    print(f"Total Validation Samples: {len(val_samples):5d} (Batches {VAL_BATCHES})")
    print("Holdout Batches (8-10):   EXCLUDED (Never decompressed, never parsed)")

    assert len(train_samples) == 3275
    assert len(val_samples) == 6271

    # 3. Verify Constraints & Pydantic Schema
    dataset_dict = {
        "name": "UCI 270 Gas Sensor Array Drift — temporal dev-only",
        "version": PROTOCOL,
        "provenance": (
            f"UCI Gas Sensor Array Drift at Different Concentrations; {SOURCE_DOI}. "
            "Extracted directly from upstream archive (batches 1-3 train, 4-7 validation). "
            "Batches 8-10 (holdout) were never opened, read or parsed. "
            "Original numeric class IDs 1..6 mapped to 0..5; 128 features in original order. "
            "No random mixing across temporal batches."
        ),
        "train": [s.model_dump() for s in train_samples],
        "validation": [s.model_dump() for s in val_samples],
    }

    DevelopmentDataset.model_validate(dataset_dict)
    print("  ✓ Pydantic DevelopmentDataset validation: PASSED")

    # 4. Check Reproducibility & Safe Artifact Writing
    out_dir = ROOT / "data/research/gas_sensor_drift"
    out_path = out_dir / "dataset_development_only.json"
    manifest_path = out_dir / "development_dataset_manifest.json"

    payload = {"dataset": dataset_dict}
    payload_json = json.dumps(payload, indent=2)
    new_sha256 = hashlib.sha256(payload_json.encode("utf-8")).hexdigest()

    print(f"\nTarget File: {out_path}")
    print(f"Payload Size:   {len(payload_json.encode('utf-8')):,} bytes")
    print(f"Payload SHA256: {new_sha256}")

    # 5. Manifest Generation & Safe Writing
    manifest = {
        "dataset_name": dataset_dict["name"],
        "protocol": PROTOCOL,
        "source": SOURCE_DOI,
        "upstream_archive": {
            "name": ARCHIVE_PATH.name,
            "sha256": archive_hash,
            "archive_stream_verification": "Streamed in chunks for container hash verification",
        },
        "target_file": {
            "relative_path": "data/research/gas_sensor_drift/dataset_development_only.json",
            "sha256": new_sha256,
            "size_bytes": len(payload_json.encode("utf-8")),
        },
        "splits": {
            "train": {
                "batches": list(TRAIN_BATCHES),
                "count": len(train_samples),
                "classes": dict(sorted(Counter(r.label for r in train_samples).items())),
            },
            "validation": {
                "batches": list(VAL_BATCHES),
                "count": len(val_samples),
                "classes": dict(sorted(Counter(r.label for r in val_samples).items())),
            },
            "holdout": {
                "status": "EXCLUDED",
                "batches": [8, 9, 10],
                "decompressed": False,
                "parsed": False,
            },
        },
        "feature_dimensions": 128,
        "sample_id_overlap": 0,
        "batch_files": batch_metadata,
    }

    manifest_json = json.dumps(manifest, indent=2)
    persist_artifacts(
        {out_path: payload_json, manifest_path: manifest_json},
        check_only=args.check_only,
        force=args.force,
    )

    print("=" * 80)
    print(f"APPROVED_SHA256 candidate: {new_sha256}")
    print("=" * 80)


if __name__ == "__main__":
    main()
