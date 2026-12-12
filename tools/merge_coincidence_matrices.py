#!/usr/bin/env python3
"""Stream independent <=1M-event coincidence shards into a native 100M matrix.

Sum raw proposal counts and W/W2 before forming any ratio. Selected is PassAll
only, conditional on its own all-Y-flow denominator. No event trees are copied.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np

from coincidence_matrix_io import (
    FINAL_EVENTS, MAXIMA, SCHEMA, STAGES, CoincidenceMatrices, _identity,
    _total, read_matrices, runs, validate_matrices, write_matrices,
)
from coincidence_response import _reject_constant, _unique_object
from merge_weighted import _new_output
from response_io import EXACT_LIMIT, checked_add

ADDITIVE_COUNTERS = frozenset({"invalid_events", "transport_violations", "capture_model_violations",
                              "captures", "missing_captures", "multiple_captures", "clamped_steps",
                              "spatial_attempts", "spatial_rejections", "generated_events"})
ADDITIVE_MASSES = frozenset({"clamp_removed_mev"})


def sha256(path: str | Path) -> str:
    """Hash a regular nonsymlink file in bounded chunks."""
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected regular nonsymlink input {path}")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _signature(path: Path) -> tuple[int, ...]:
    s = path.stat()
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


def _receipt(path: Path, input_path: Path, digest: str, response: CoincidenceMatrices) -> dict[str, Any]:
    before = _signature(path)
    receipt_digest = sha256(path)
    with path.open() as stream:
        value = json.load(stream, parse_constant=_reject_constant, object_pairs_hook=_unique_object)
    _identity(value)
    if _signature(path) != before:
        raise ValueError("Acceptance receipt changed while reading")
    if type(value.get("acceptance_schema_version")) is not int or value["acceptance_schema_version"] != 1:
        raise ValueError("Unknown acceptance receipt schema")
    manifest = response.manifest
    for key in ("job_id", "seed", "generated_events"):
        if type(value.get(key)) is not type(manifest.get(key)) or value[key] != manifest[key]:
            raise ValueError(f"Receipt {key} differs from shard")
    record = value.get("files", {}).get("output", {})
    if record.get("sha256") != digest or Path(record.get("path", "")).resolve() != input_path:
        raise ValueError("Receipt output path/hash mismatch")
    validation = value.get("validation", {})
    if type(validation.get("generated_events")) is not int or validation["generated_events"] != manifest["generated_events"]:
        raise ValueError("Receipt generated_events mismatch")
    for key in ("invalid_events", "transport_violations", "capture_model_violations"):
        if type(validation.get(key)) is not int or validation[key] != 0:
            raise ValueError(f"Receipt lacks zero scientific counter {key}")
    # If the runner supplies these hashes, they must certify exactly the current
    # source/config objects, not a path name or an approximate physics subset.
    for key, obj in (("source_manifest_sha256", manifest["source_manifest"]),
                     ("configuration_sha256", manifest["configuration"])):
        if key in validation and validation[key] != hashlib.sha256(_identity(obj).encode()).hexdigest():
            raise ValueError(f"Receipt {key} mismatch")
    return {"path": str(path), "sha256": receipt_digest, "content": value}


def _add(left: CoincidenceMatrices, right: CoincidenceMatrices) -> None:
    if left.stages.keys() != right.stages.keys():
        raise ValueError("Stage sets differ between shards; refusing partial stage aggregation")
    for stage in left.stages:
        a, b = left.stages[stage], right.stages[stage]
        for k in ("count", "w", "w2"):
            a[k] = (a[k] + b[k]).tocsr()
            if k == "count":
                if np.any(a[k].data >= EXACT_LIMIT):
                    raise ValueError("Merged cell counts exceed exact ROOT limit")
                checked_add(a["row_count"], b["row_count"], stage)
            else:
                a[f"row_{k}"] += b[f"row_{k}"]
    for k in ("count", "w", "w2"):
        if k == "count":
            checked_add(left.generated[k], right.generated[k], "Generated")
        else:
            left.generated[k] += right.generated[k]
    if left.diagnostics.keys() != right.diagnostics.keys():
        raise ValueError("Diagnostic triplets differ; refusing partial diagnostic aggregation")
    for name, a in left.diagnostics.items():
        b = right.diagnostics[name]
        if not np.array_equal(a["edges"], b["edges"]) or a.get("labels") != b.get("labels"):
            raise ValueError(f"{name}: diagnostic axes/labels differ")
        for k in ("count", "w", "w2"):
            if k == "count":
                checked_add(a[k], b[k], name)
            else:
                a[k] += b[k]


def _merge(inputs: Iterable[tuple[CoincidenceMatrices, dict[str, Any]]], expected_events: int | None,
           *, copy_first: bool) -> CoincidenceMatrices:
    if expected_events is not None and (type(expected_events) is not int or expected_events <= 0):
        raise ValueError("expected_events must be a positive integer")
    merged = None
    configuration = None
    jobs, seeds = set(), set()
    records, provenance = [], []
    diagnostic_keys = None
    diagnostics: dict[str, Any] = {"scientific_valid": True, "neutron_processes_verified": True}
    total = 0
    for response, source in inputs:
        validate_matrices(response)
        identity = _identity({key: response.manifest[key] for key in ("configuration", "source_manifest", "cuts")})
        if configuration is not None and identity != configuration:
            raise ValueError("Configuration/source_manifest/cuts mismatch: exact identity required")
        configuration = identity
        for run in runs(response.manifest):
            if run["job_id"] in jobs or run["seed"] in seeds:
                raise ValueError("Duplicate job_id or seed: correlated random streams")
            jobs.add(run["job_id"])
            seeds.add(run["seed"])
            records.append(copy.deepcopy(run))
        total += response.manifest["generated_events"]
        if total >= EXACT_LIMIT:
            raise ValueError("Merged logical N exceeds exact ROOT limit")
        original = copy.deepcopy(response.manifest)
        provenance.append({**source, "manifest": original})
        current = original["diagnostics"]
        keys = set(current) & (ADDITIVE_COUNTERS | ADDITIVE_MASSES | set(MAXIMA))
        keys |= {k for k in current if k.startswith("max_") or k.startswith("min_")}
        if diagnostic_keys is not None and keys != diagnostic_keys:
            raise ValueError("Explicit additive/extrema diagnostic fields differ")
        diagnostic_keys = keys
        for key in keys:
            value = current[key]
            if key in ADDITIVE_COUNTERS:
                if type(value) is not int or value < 0:
                    raise ValueError(f"Invalid additive diagnostic {key}")
                diagnostics[key] = diagnostics.get(key, 0) + value
            elif key in ADDITIVE_MASSES:
                if type(value) not in (int, float) or not np.isfinite(value) or value < 0:
                    raise ValueError(f"Invalid additive diagnostic {key}")
                diagnostics[key] = diagnostics.get(key, 0.0) + value
            else:
                if type(value) not in (int, float) or not np.isfinite(value):
                    raise ValueError(f"Invalid diagnostic extremum {key}")
                operator = min if key.startswith("min_") else max
                diagnostics[key] = operator(diagnostics.get(key, value), value)
        if merged is None:
            merged = copy.deepcopy(response) if copy_first else response
        else:
            _add(merged, response)
        del response
    if merged is None:
        raise ValueError("At least one independent input shard required")
    if expected_events is not None and total != expected_events:
        raise ValueError(f"Expected {expected_events} events, got {total}")
    merged.manifest = {
        "schema": SCHEMA, "production_matrices": True, "generated_events": total,
        "configuration": copy.deepcopy(merged.manifest["configuration"]),
        "source_manifest": copy.deepcopy(merged.manifest["source_manifest"]),
        "cuts": copy.deepcopy(merged.manifest["cuts"]), "official_selection_stage": "unknown",
        "runs": records, "diagnostics": diagnostics,
        "merge": {"method": "sum raw flow-inclusive Count/W/W2 before conditional weighted ratios",
                  "inputs": provenance, "generated_events": total,
                  "normalized_denominator": "Selected=PassAll; selected W row sum over all Y flows",
                  "preselection_denominator": "Pre=FV800; pre W row sum over all Y flows",
                  "normalized_errors": "weighted marginal self-normalized ratio influence variance",
                  "nonadditive_diagnostics": "unknown statistics retained in full input manifests; extrema min/max, never summed",
                  "event_trees": "forbidden"},
    }
    validate_matrices(merged, expected_events)
    return merged


def merge_responses(responses: Iterable[CoincidenceMatrices], *, expected_events: int | None = None) -> CoincidenceMatrices:
    """Merge validated responses without mutating callers; intended for tests."""
    return _merge(((response, {}) for response in responses), expected_events, copy_first=True)


def merge_files(inputs: Iterable[str | Path], output: str | Path, *, expected_events: int = FINAL_EVENTS,
                receipts: Iterable[str | Path] | None = None) -> CoincidenceMatrices:
    """Hash and stream shards/optional runner receipts; atomically publish new ROOT.

    Default final assertion is exactly 100M. A smaller explicit expected_events
    permits real checkpoint merges and synthetic tests; never fabricates events.
    """
    output = Path(output).absolute()
    _new_output(output)
    receipt_paths = iter(receipts) if receipts is not None else None

    def incoming() -> Iterable[tuple[CoincidenceMatrices, dict[str, Any]]]:
        for item in inputs:
            raw = Path(item)
            if raw.is_symlink():
                raise ValueError("Input symlinks forbidden")
            path = raw.resolve(strict=True)
            before = _signature(path)
            digest = sha256(path)
            response = read_matrices(path)
            if _signature(path) != before:
                raise ValueError(f"Input changed while hashing/reading {path}")
            # Campaign inputs are independently generated <=1M shards, never
            # an existing aggregate relabelled as a fresh random stream.
            if "runs" in response.manifest and len(runs(response.manifest)) != 1:
                raise ValueError("Input must be a single independent <=1M shard")
            source: dict[str, Any] = {"input": str(path), "sha256": digest, "checksum_algorithm": "SHA256"}
            if receipt_paths is not None:
                try:
                    receipt_path = Path(next(receipt_paths)).absolute()
                except StopIteration as error:
                    raise ValueError("Too few acceptance receipts") from error
                source["acceptance_receipt"] = _receipt(receipt_path, path, digest, response)
            yield response, source
            del response
        if receipt_paths is not None:
            try:
                next(receipt_paths)
            except StopIteration:
                return
            raise ValueError("Too many acceptance receipts")

    merged = _merge(incoming(), expected_events, copy_first=False)
    write_matrices(output, merged)
    return merged


def main(argv: list[str] | None = None) -> int:
    """Run the canonical flow-preserving production merge command."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", action="append", type=Path, required=True)
    parser.add_argument("--receipt", action="append", type=Path, help="Optional paired acceptance JSON, in input order")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-events", type=int, default=FINAL_EVENTS)
    args = parser.parse_args(argv)
    try:
        result = merge_files(args.input, args.output, expected_events=args.expected_events, receipts=args.receipt)
    except (ValueError, KeyError, TypeError, OSError, OverflowError) as error:
        parser.exit(2, f"merge_coincidence_matrices: {error}\n")
    print(f"Created {args.output.absolute()}; {len(result.manifest['runs'])} independent runs, N={result.manifest['generated_events']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
