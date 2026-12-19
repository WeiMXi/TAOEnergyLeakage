"""Shared atomic filesystem, JSON digest, lock, and timing helpers for campaigns."""
from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from typing import Any, Iterator
import uuid

BASE = Path(__file__).resolve().parents[1]


class CampaignError(RuntimeError):
    """An input, checkpoint, admission or verification failure; never retry silently."""


def absolute_path(path: str | Path) -> Path:
    """Resolve paths against the project base, not ambient cwd."""
    path = Path(path).expanduser()
    # Never resolve a supplied symlink before checking it: that would silently
    # bless a linked output/lock/campaign or mutable linked input.
    return Path(os.path.abspath(path if path.is_absolute() else BASE / path))


def canonical_json(value: Any) -> bytes:
    """Encode deterministic finite JSON for immutable contract digests."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def json_digest(value: Any) -> str:
    """Return a SHA-256 digest of canonical finite JSON."""
    return hashlib.sha256(canonical_json(value)).hexdigest()


def file_digest(path: Path) -> str:
    """Hash a regular nonsymlink file without loading it into memory."""
    if path.is_symlink() or not path.is_file():
        raise CampaignError(f"Expected a regular nonsymlink file: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"Nonfinite JSON constant: {value}")


def read_json(path: Path) -> dict[str, Any]:
    """Read and validate a finite JSON object from a regular nonsymlink file."""
    file_digest(path)
    try:
        value = json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_json_constant)
        if not isinstance(value, dict):
            raise ValueError("expected an object")
        canonical_json(value)
        return value
    except (ValueError, TypeError) as error:
        raise CampaignError(f"Invalid JSON {path}: {error}") from error


def _sync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def write_json(path: Path, value: dict[str, Any], *, replace: bool = False) -> None:
    """Durably publish JSON atomically; only the checkpoint may be replaced."""
    encoded = canonical_json(value) + b"\n"
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.incomplete")
    with temporary.open("xb") as stream:
        stream.write(encoded)
        stream.flush()
        os.fsync(stream.fileno())
    if replace:
        if path.is_symlink():
            raise CampaignError(f"Refusing symlink checkpoint: {path}")
        os.replace(temporary, path)
    else:
        # link, unlike rename, is atomic AND refuses an existing destination.
        os.link(temporary, path)
        temporary.unlink()
    _sync_directory(path.parent)


def publish_file(temporary: Path, final: Path) -> None:
    """Durably publish a completed temporary file to a new destination."""
    file_digest(temporary)
    with temporary.open("rb") as stream:
        os.fsync(stream.fileno())
    os.link(temporary, final)
    temporary.unlink()
    _sync_directory(final.parent)


def load_source_manifest(path: Path) -> dict[str, Any]:
    """Read the audited source contract lazily (CLI help needs no ROOT packages)."""
    tools = str(BASE / "tools")
    if tools not in sys.path:
        sys.path.insert(0, tools)
    from source_contract import read_source_manifest

    return read_source_manifest(path)


@contextlib.contextmanager
def campaign_lock(campaign: Path) -> Iterator[None]:
    """Acquire an exclusive non-blocking lock on the campaign directory."""
    path = campaign / "campaign.lock"
    if path.is_symlink():
        raise CampaignError("Refusing symlink campaign lock")
    with path.open("a+b") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise CampaignError("Campaign is already owned by another runner") from error
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def validate_statistics(path: Path, shard: dict[str, Any]) -> dict[str, Any]:
    """Verify the timing and peak-RSS record emitted by run_timed.py."""
    record = read_json(path)
    if type(record.get("returncode")) is not int or record["returncode"] != 0 or record.get("command") != shard["command"]:
        raise CampaignError("Timing record command/returncode mismatch")
    for key in ("wall_seconds", "user_cpu_seconds", "system_cpu_seconds", "peak_resident_bytes"):
        value = record.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise CampaignError(f"Missing/invalid independent timing measurement: {key}")
    if record.get("measurement") != "getrusage(RUSAGE_CHILDREN); one command per fresh runner process":
        raise CampaignError("Unexpected RSS measurement backend")
    return record
