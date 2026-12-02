"""Deterministic OpenML registration, with no source cache or holdout export.

Drop missing/nonfinite rows and duplicate feature rows before a stratified
60/20/20 split. Stratified subsampling caps train/validation/test at
5000/10000/5000. Ordinal feature vocabularies are fitted on train only;
unseen categories map to -1. Source labels are encoded in sorted order.
"""

import hashlib
import json
import logging
import math
import numbers
import socket
import time
from contextlib import contextmanager

from src.experiments.schemas import Dataset

logger = logging.getLogger(__name__)

# Version tag of the source hash below. Registrations made before it existed recorded a hash of
# pandas.util.hash_pandas_object (no "source_hash_method" in provenance), which can change with the
# pandas version; re-registering such a dataset under this code yields a new provenance and dataset id.
SOURCE_HASH_METHOD = "canonical_json_v1"


def _canonical_value(value):
    if value is None or type(value).__name__ in {"NAType", "NaTType"}:
        return None
    if isinstance(value, str):
        return value
    if isinstance(value, bool) or type(value).__name__ in {"bool", "bool_"}:
        return bool(value)
    if isinstance(value, numbers.Integral):
        return int(value)
    if isinstance(value, numbers.Real):
        number = float(value)
        if math.isnan(number):
            return None
        return repr(number) if not math.isinf(number) else ("inf" if number > 0 else "-inf")
    return str(value)


def source_sha256(data, target):
    """sha256 of a canonical JSON serialisation of column names, values (numbers as repr(float),
    missing as null, others as str) and the target, in row order; independent of the pandas version."""
    digest = hashlib.sha256()
    columns = [str(c) for c in data.columns]
    digest.update(
        json.dumps(
            {"columns": columns, "rows": len(data), "target": str(getattr(target, "name", ""))},
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
    )
    for column in data.columns:
        values = [_canonical_value(v) for v in data[column].tolist()]
        digest.update(json.dumps(values, separators=(",", ":")).encode())
    digest.update(json.dumps([_canonical_value(v) for v in target.tolist()], separators=(",", ":")).encode())
    return digest.hexdigest()


@contextmanager
def _socket_timeout(seconds):
    """Bound every blocking socket operation of the download (the OpenML client sets none)."""
    previous = socket.getdefaulttimeout()
    socket.setdefaulttimeout(seconds)
    try:
        yield
    finally:
        socket.setdefaulttimeout(previous)


def fetch_verified(
    openml_id, *, fetcher=None, timeout_seconds=180, expected_source_sha256=None, attempts=3, retry_delay_seconds=10.0
):
    """Fetch an OpenML dataset in memory with a socket timeout; with ``expected_source_sha256`` a
    download whose canonical source hash differs (e.g. a corrupted transfer) is retried and never
    returned. Failed or mismatching attempts are retried up to ``attempts`` times; only error types,
    counts and hashes are logged."""
    from sklearn.datasets import fetch_openml

    fetch = fetcher or fetch_openml
    last = None
    for attempt in range(1, max(1, int(attempts)) + 1):
        try:
            with _socket_timeout(timeout_seconds):
                source = fetch(data_id=openml_id, as_frame=True, cache=False)
            digest = source_sha256(source.data, source.target)
            if expected_source_sha256 is None or digest == expected_source_sha256:
                return source, digest
            last = "source hash mismatch"
            logger.warning("OpenML %s attempt %s: source hash mismatch (rows=%s)", openml_id, attempt, len(source.data))
        except Exception as exc:  # noqa: BLE001 - download/parse failures are retried, then reported
            last = type(exc).__name__
            logger.warning("OpenML %s attempt %s failed: %s", openml_id, attempt, last)
        if attempt < attempts and retry_delay_seconds:
            time.sleep(retry_delay_seconds)
    raise ValueError(f"OpenML {openml_id}: no verified download after {attempts} attempt(s) ({last})")


def register_openml(
    repository,
    project_id,
    openml_id,
    *,
    seed=42,
    fetcher=None,
    timeout_seconds=180,
    expected_source_sha256=None,
    attempts=3,
    retry_delay_seconds=10.0,
):
    """Fetch in memory and register; return only identity, counts and hashes.

    ``fetcher`` is injectable for offline fixtures. No Dataset escapes this
    function except through the repository's existing registration boundary.
    The download runs under a socket timeout; ``expected_source_sha256`` (the canonical
    ``source_sha256``) refuses any other download before preprocessing.
    """
    import numpy as np
    import pandas as pd
    from sklearn.model_selection import train_test_split

    if isinstance(openml_id, bool) or not isinstance(openml_id, int) or openml_id <= 0:
        raise ValueError("OpenML id must be a positive integer")
    source, checksum = fetch_verified(
        openml_id,
        fetcher=fetcher,
        timeout_seconds=timeout_seconds,
        expected_source_sha256=expected_source_sha256,
        attempts=attempts,
        retry_delay_seconds=retry_delay_seconds,
    )
    frame = source.data.copy()
    if not 1 <= frame.shape[1] <= 128:
        raise ValueError("OpenML dataset must have 1 to 128 features; no truncation is performed")
    target = source.target
    if getattr(target, "ndim", 1) != 1:
        raise ValueError("Only single-target classification is supported")
    original_count = len(frame)
    good = frame.notna().all(axis=1) & target.notna()
    for column in frame.select_dtypes(include="number"):
        good &= np.isfinite(frame[column])
    missing_count = int((~good).sum())
    frame, target = frame.loc[good], target.loc[good]
    unique = ~frame.duplicated(keep="first")
    duplicates = int((~unique).sum())
    frame, target = frame.loc[unique], target.loc[unique].astype(str)
    labels = sorted(target.unique().tolist())
    if not 2 <= len(labels) <= 100:
        raise ValueError("Classification requires 2 to 100 classes")
    y = target.map({label: i for i, label in enumerate(labels)}).to_numpy()
    indices = np.arange(len(frame))
    try:
        development, test = train_test_split(indices, test_size=0.2, random_state=seed, stratify=y)
        train, validation = train_test_split(development, test_size=0.25, random_state=seed, stratify=y[development])
        splits = {"train": train, "validation": validation, "test": test}
        before_cap = {name: len(rows) for name, rows in splits.items()}
        for name, cap in (("train", 5000), ("validation", 10000), ("test", 5000)):
            rows = splits[name]
            if len(rows) > cap:
                splits[name], _ = train_test_split(rows, train_size=cap, random_state=seed, stratify=y[rows])
    except ValueError:
        raise ValueError("Insufficient class counts for deterministic stratified splitting") from None
    encodings = {}
    x = np.empty(frame.shape, dtype=float)
    for i, column in enumerate(frame.columns):
        if pd.api.types.is_numeric_dtype(frame[column]):
            x[:, i] = frame[column].to_numpy(dtype=float)
        else:
            vocabulary = sorted(frame.iloc[splits["train"]][column].astype(str).unique().tolist())
            mapping = {value: code for code, value in enumerate(vocabulary)}
            encodings[str(column)] = mapping
            x[:, i] = frame[column].astype(str).map(mapping).fillna(-1).to_numpy(dtype=float)
    provenance = {
        "source": "OpenML",
        "openml_id": openml_id,
        "version": str(source.details["version"]),
        "source_sha256": checksum,
        "source_hash_method": SOURCE_HASH_METHOD,
        "source_md5": source.details.get("md5_checksum"),
        "split_seed": seed,
        "split_proportions": [0.6, 0.2, 0.2],
        "preprocessing": {
            "missing": "drop",
            "missing_rows": missing_count,
            "duplicate_features": "keep_first",
            "duplicate_rows": duplicates,
            "ordinal_encoding_train_only": encodings,
            "unknown_category": -1,
            "labels": {label: i for i, label in enumerate(labels)},
            "stratified_caps": {"train": 5000, "validation": 10000, "test": 5000},
            "rows_before_cap": before_cap,
            "source_rows": original_count,
        },
    }
    encoded = json.dumps(provenance, sort_keys=True, separators=(",", ":"))
    if len(encoded) > 2000:
        # Known limitation: train-fitted ordinal vocabularies are stored in provenance, so datasets with
        # many or high-cardinality categorical features cannot be registered (no silent truncation).
        raise ValueError(
            f"OpenML preprocessing metadata is {len(encoded)} characters, above the 2000-character dataset "
            f"provenance limit ({len(encodings)} ordinal-encoded categorical features); registration refused"
        )
    rows = {
        name: [
            {"sample_id": f"openml-{openml_id}-{int(i)}", "features": x[i].tolist(), "label": int(y[i])}
            for i in selected
        ]
        for name, selected in splits.items()
    }
    # Suppress validation exception payloads: they may embed input rows.
    try:
        dataset = Dataset(
            name=str(source.details["name"]), version=str(source.details["version"]), provenance=encoded, **rows
        )
    except ValueError:
        raise ValueError("Prepared OpenML dataset does not satisfy the classification contract") from None
    registered = repository.register_dataset(project_id, dataset)
    return {
        "dataset_id": registered["dataset_id"],
        "openml_id": openml_id,
        "rows": {name: len(selected) for name, selected in splits.items()},
        "features": frame.shape[1],
        "source_sha256": checksum,
        "provenance_sha256": hashlib.sha256(encoded.encode()).hexdigest(),
    }
