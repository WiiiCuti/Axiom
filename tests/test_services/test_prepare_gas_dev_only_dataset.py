"""Artifact safety tests using temporary synthetic files, never real gas data."""

import subprocess
import sys
from pathlib import Path

import pytest

from scripts.prepare_gas_dev_only_dataset import persist_artifacts


@pytest.fixture
def artifacts(tmp_path):
    return {tmp_path / "dataset.json": '{"synthetic": true}', tmp_path / "manifest.json": '{"version": 1}'}


def forbid_writes(monkeypatch):
    original = Path.open

    def guarded_open(path, mode="r", *args, **kwargs):
        assert not any(flag in mode for flag in "wax+"), f"Unexpected write: {path}"
        return original(path, mode, *args, **kwargs)

    def forbidden(*args, **kwargs):
        pytest.fail("Unexpected filesystem mutation")

    monkeypatch.setattr(Path, "open", guarded_open)
    monkeypatch.setattr(Path, "mkdir", forbidden)
    monkeypatch.setattr(Path, "unlink", forbidden)


@pytest.mark.parametrize("check_only", [False, True])
def test_matching_pair_is_preserved(artifacts, monkeypatch, check_only):
    for path, content in artifacts.items():
        path.write_text(content)
    before = {path: path.stat().st_mtime_ns for path in artifacts}
    forbid_writes(monkeypatch)
    persist_artifacts(artifacts, check_only=check_only)
    assert {path: path.stat().st_mtime_ns for path in artifacts} == before


@pytest.mark.parametrize("index", [0, 1])
@pytest.mark.parametrize("check_only", [False, True])
def test_mismatched_file_rejects_entire_pair(artifacts, monkeypatch, index, check_only):
    for path, content in artifacts.items():
        path.write_text(content)
    list(artifacts)[index].write_text("different")
    before = {path: path.read_bytes() for path in artifacts}
    forbid_writes(monkeypatch)
    with pytest.raises(FileExistsError, match="Artifact differs"):
        persist_artifacts(artifacts, check_only=check_only)
    assert {path: path.read_bytes() for path in artifacts} == before


@pytest.mark.parametrize("index", [0, 1])
def test_check_only_requires_each_file(artifacts, monkeypatch, index):
    other = list(artifacts)[1 - index]
    other.write_text(artifacts[other])
    forbid_writes(monkeypatch)
    with pytest.raises(FileNotFoundError, match="Required artifact missing"):
        persist_artifacts(artifacts, check_only=True)


def test_check_only_does_not_create_directory(tmp_path, monkeypatch):
    destination = tmp_path / "missing" / "dataset.json"
    forbid_writes(monkeypatch)
    with pytest.raises(FileNotFoundError):
        persist_artifacts({destination: "synthetic"}, check_only=True)
    assert not destination.parent.exists()


def test_conflicting_flags_rejected_before_io(artifacts, monkeypatch):
    forbid_writes(monkeypatch)
    with pytest.raises(ValueError, match="mutually exclusive"):
        persist_artifacts(artifacts, check_only=True, force=True)


def test_cli_rejects_conflicting_flags_before_archive_access(tmp_path):
    script = Path(__file__).resolve().parents[2] / "scripts/prepare_gas_dev_only_dataset.py"
    result = subprocess.run(
        [sys.executable, str(script), "--check-only", "--force"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 2
    assert "not allowed with argument" in result.stderr
    assert "Upstream Archive" not in result.stdout


def test_default_creates_pair_exclusively(artifacts, monkeypatch):
    original = Path.open
    modes = []

    def observe(path, mode="r", *args, **kwargs):
        modes.append(mode)
        return original(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", observe)
    persist_artifacts(artifacts)
    assert modes == ["xb", "xb"]
    assert {path: path.read_text() for path in artifacts} == artifacts


def test_manifest_conflict_does_not_create_dataset(artifacts):
    dataset, manifest = artifacts
    manifest.write_text("old manifest")
    with pytest.raises(FileExistsError):
        persist_artifacts(artifacts)
    assert not dataset.exists()
    assert manifest.read_text() == "old manifest"


@pytest.mark.parametrize("force", [False, True])
def test_competing_creator_preserved_and_reservations_cleaned(artifacts, monkeypatch, force):
    dataset, manifest = artifacts
    original = Path.open

    def competing_open(path, mode="r", *args, **kwargs):
        if path == manifest and mode == "xb":
            with original(path, "wb") as output:
                output.write(b"competitor")
        return original(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", competing_open)
    with pytest.raises(FileExistsError):
        persist_artifacts(artifacts, force=force)
    assert not dataset.exists()
    assert manifest.read_bytes() == b"competitor"


def test_explicit_force_updates_pair(artifacts):
    for path in artifacts:
        path.write_text("old")
    persist_artifacts(artifacts, force=True)
    assert {path: path.read_text() for path in artifacts} == artifacts
    persist_artifacts(artifacts, check_only=True)
