"""Stream independent weighted-v2 ROOT files into a new native response sidecar.

Counts are proposal audits, not probabilities. Add counts/W/W2 before deriving
conditional probabilities and finite-sample marginal ratio errors. Input event
TTrees are deliberately not copied, and no official detector response is replaced.
"""
from __future__ import annotations

import argparse
from collections.abc import Iterable
import copy
import ctypes
import errno
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any

import numpy as np
import uproot
from scipy import sparse

from response_io import (
    EXACT_LIMIT, checked_add, histogram_1d, histogram_2d, integer_counts, row_status,
    validate_axis_titles, validate_edges,
)
from weighted_response import (
    CHANNELS, FVS, MOMENT_ATOL, MOMENT_RTOL, WeightedResponse,
    read_weighted_response, validate_weighted_response,
)

# An integer-valued maximum is still a maximum, not an additive counter.
ADDITIVE_COUNTERS = frozenset({
    "invalid_events", "energy_violations", "events", "processed_batches",
    "tn_truncated_draws", "spatial_attempts", "spatial_rejections",
    "spatial_accepted", "edep_clamped_steps", "edep_clamped_uev",
    "edep_clamped_events", "edep_clamped_prompt_uev", "edep_clamped_window_uev",
})
ADDITIVE_MASSES = frozenset({"tn_truncated_mass"})
SCIENTIFIC_FAILURES = frozenset({"invalid_events", "energy_violations"})


def validate_scientific_metadata(value: Any, location: str = "manifest") -> None:
    """Reject failure counters even in nested run/previous-merge provenance."""
    if isinstance(value, dict):
        for key, item in value.items():
            path = f"{location}.{key}"
            if key in SCIENTIFIC_FAILURES and (type(item) is not int or item != 0):
                raise ValueError(f"Failed scientific validation: {path} must be integer zero")
            validate_scientific_metadata(item, path)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            validate_scientific_metadata(item, f"{location}[{index}]")


def generated_events(response: WeightedResponse, *, required: bool = True) -> int:
    """Audit logical N against flow-inclusive counts, using Python integer sums.

    The ordinary weighted reader permits historical toy runs without N. Campaign
    merges do not: every input must have runs.generated_events matching its own
    Generated/Counts before any accumulation or expected-total assertion.
    """
    total = sum(map(int, response.generated_counts))
    runs = response.manifest["runs"]
    if not required and any("generated_events" not in run for run in runs):
        return total
    for run in runs:
        if type(run.get("generated_events")) is not int or run["generated_events"] < 0:
            raise ValueError("Every campaign run requires nonnegative integer generated_events")
    logical = sum(run["generated_events"] for run in runs)
    if logical != total:
        raise ValueError(f"Generated/Counts total {total} differs from runs.generated_events {logical}")
    return logical


def _validate(response: WeightedResponse, *, canonical: bool) -> None:
    validate_weighted_response(response, canonical=canonical)
    validate_edges(response.x_edges, "X")
    validate_edges(response.y_edges, "Y")
    if response.manifest["schema_version"] != 2 or response.adapter != "importance-v2-weight-moments":
        raise ValueError("merge_weighted requires explicit importance schema-v2 weight moments")
    validate_scientific_metadata(response.manifest)


def _configuration(response: WeightedResponse) -> str:
    # JSON identity also distinguishes booleans from numeric values (True == 1
    # in Python), and includes every source, proposal, reactor and physics field.
    return json.dumps(response.manifest["configuration"], sort_keys=True, allow_nan=False, separators=(",", ":"))


def _add(left: WeightedResponse, right: WeightedResponse) -> None:
    for channel in CHANNELS:
        checked_add(left.counts[channel], right.counts[channel], channel)
        left.sumw[channel] = left.sumw[channel] + right.sumw[channel]
        left.sumw2[channel] = left.sumw2[channel] + right.sumw2[channel]
    for fv in FVS:
        checked_add(left.row_counts[fv], right.row_counts[fv], fv)
        left.row_sumw[fv] += right.row_sumw[fv]
        left.row_sumw2[fv] += right.row_sumw2[fv]
    checked_add(left.generated_counts, right.generated_counts, "Generated/Counts")
    left.generated_sumw += right.generated_sumw
    left.generated_sumw2 += right.generated_sumw2


def _merge(
    responses: Iterable[tuple[WeightedResponse, dict[str, Any]]], *, canonical: bool,
    require_generated_events: bool, expected_events: int | None, copy_first: bool,
) -> WeightedResponse:
    if expected_events is not None and (type(expected_events) is not int or expected_events < 0):
        raise ValueError("expected_events must be a nonnegative integer")
    strict_events = require_generated_events or expected_events is not None
    merged = None
    configuration = None
    jobs: set[str] = set()
    seeds: set[int] = set()
    runs, provenance = [], []
    diagnostics: dict[str, int | float] = {}
    additive_keys = None
    logical_total = 0
    for response, source in responses:
        _validate(response, canonical=canonical)
        logical_total += generated_events(response, required=strict_events)
        identity = _configuration(response)
        if merged is not None:
            if identity != configuration:
                raise ValueError("Configuration mismatch: every source/proposal/reactor/physics field must match exactly")
            if not np.array_equal(response.x_edges, merged.x_edges) or not np.array_equal(response.y_edges, merged.y_edges):
                raise ValueError("Merge axes mismatch")
        for run in response.manifest["runs"]:
            if run["job_id"] in jobs or run["seed"] in seeds:
                raise ValueError("Duplicate job_id or seed: correlated random streams cannot be merged")
            jobs.add(run["job_id"])
            seeds.add(run["seed"])
            runs.append(copy.deepcopy(run))
        original = copy.deepcopy(response.manifest)
        provenance.append({**source, "manifest": original})
        current = original["diagnostics"]
        present = current.keys() & (ADDITIVE_COUNTERS | ADDITIVE_MASSES)
        if additive_keys is not None and present != additive_keys:
            raise ValueError("Inputs have different explicit additive diagnostic fields; cannot report a partial sum")
        additive_keys = present
        for key in present:
            value = current[key]
            if key in ADDITIVE_COUNTERS:
                if type(value) is not int or value < 0:
                    raise ValueError(f"Invalid additive diagnostic counter {key}")
            elif type(value) not in (int, float) or not np.isfinite(value) or value < 0:
                raise ValueError(f"Invalid additive diagnostic mass {key}")
            diagnostics[key] = diagnostics.get(key, 0) + value
        if merged is None:
            merged = copy.deepcopy(response) if copy_first else response
            configuration = identity
        else:
            _add(merged, response)
        # Do not retain response arrays in provenance or in a list of inputs.
        del response
    if merged is None:
        raise ValueError("At least one input is required")
    if expected_events is not None and logical_total != expected_events:
        raise ValueError(f"Expected {expected_events} generated events, got logical N={logical_total}")
    merged.manifest = {
        "schema_version": 2, "configuration": copy.deepcopy(merged.manifest["configuration"]),
        "runs": runs, "diagnostics": diagnostics,
        "merge": {
            "method": "sum flow-inclusive raw counts/W/W2 before ratios",
            "generated_events": logical_total, "inputs": provenance,
            "additive_diagnostics": sorted(diagnostics),
            "nonadditive_policy": "extrema/statistics retained in original runs and full per-input manifests; not summed or averaged",
            "event_trees": "not copied; independent run and input provenance retained",
            "normalized_errors": "finite-sample self-normalized marginal ratio variance; not full systematics",
        },
    }
    _validate(merged, canonical=canonical)
    generated_events(merged, required=strict_events)
    return merged


def merge_responses(
    responses: Iterable[WeightedResponse], *, canonical: bool = True,
    require_generated_events: bool = False, expected_events: int | None = None,
) -> WeightedResponse:
    """Merge an iterable without mutating callers; canonical=False is for toys.

    Only the accumulator and one incoming response are retained. Full ROOT-file
    provenance including SHA256 is supplied by merge_files, not this toy helper.
    """
    def incoming() -> Iterable[tuple[WeightedResponse, dict[str, Any]]]:
        for response in responses:
            yield response, {}
            del response

    return _merge(incoming(), canonical=canonical,
                  require_generated_events=require_generated_events,
                  expected_events=expected_events, copy_first=True)


def normalized_moments(
    sumw: Any, sumw2: Any, row_sumw: np.ndarray, row_sumw2: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return p=Wcell/Wrow and its weighted marginal variance, retaining flows.

    Var(p) = ((1-p)^2 W2cell + p^2 (W2row-W2cell)) / Wrow^2.
    Only a roundoff-sized negative difference W2row-W2cell is clipped; physical
    discrepancies and nonfinite/negative inputs fail rather than being repaired.
    """
    w = sumw.toarray() if sparse.issparse(sumw) else np.asarray(sumw, dtype=float)
    w2 = sumw2.toarray() if sparse.issparse(sumw2) else np.asarray(sumw2, dtype=float)
    rows, rows2 = np.asarray(row_sumw, float), np.asarray(row_sumw2, float)
    if w.ndim != 2 or w.shape != w2.shape or rows.shape != (w.shape[0],) or rows2.shape != rows.shape:
        raise ValueError("Normalized moment shape mismatch")
    for value in (w, w2, rows, rows2):
        if not np.all(np.isfinite(value)) or np.any(value < 0):
            raise ValueError("Normalized moments must be finite and nonnegative")
    if np.any((rows == 0) != (rows2 == 0)) or np.any((w == 0) != (w2 == 0)):
        raise ValueError("Normalized moment zero-weight support mismatch")
    for cells, total in ((w, rows), (w2, rows2)):
        if np.any(cells > total[:, None] + MOMENT_ATOL + MOMENT_RTOL * total[:, None]):
            raise ValueError("Normalized cell moments exceed their row moments")
        if np.any((total[:, None] == 0) & (cells != 0)):
            raise ValueError("Nonzero cell moment in an empty row")
    p = np.divide(w, rows[:, None], out=np.zeros_like(w), where=rows[:, None] > 0)
    other_w2 = np.maximum(rows2[:, None] - w2, 0.0)
    numerator = (1.0 - p) ** 2 * w2 + p ** 2 * other_w2
    # Sequential division avoids unnecessarily underflowing a very small W^2.
    variance = np.divide(numerator, rows[:, None], out=np.zeros_like(w), where=rows[:, None] > 0)
    np.divide(variance, rows[:, None], out=variance, where=rows[:, None] > 0)
    if not np.all(np.isfinite(p)) or not np.all(np.isfinite(variance)):
        raise ValueError("Nonfinite normalized probabilities/variances")
    return p, variance


def _new_output(path: Path) -> None:
    if os.path.lexists(path):
        raise FileExistsError(f"Refusing to overwrite existing output or symlink {path}")
    for parent in path.parents:
        if parent.is_symlink():
            raise ValueError(f"Refusing output through symlink directory {parent}")
    if not path.parent.is_dir():
        raise FileNotFoundError(f"Output directory does not exist: {path.parent}")


def _publish_new(partial: Path, output: Path) -> None:
    """Atomically rename without replacing a path created while we were writing."""
    _new_output(output)
    libc = ctypes.CDLL(None, use_errno=True)
    rename = getattr(libc, "renameat2", None)
    if rename is not None:
        rename.argtypes = (ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint)
        rename.restype = ctypes.c_int
        if rename(-100, os.fsencode(partial), -100, os.fsencode(output), 1) == 0:  # RENAME_NOREPLACE
            return
        error = ctypes.get_errno()
        if error not in (errno.ENOSYS, errno.EINVAL, errno.ENOTSUP):
            raise OSError(error, os.strerror(error), str(output))
    # Portable same-filesystem no-clobber publication when renameat2 is absent.
    # The finished inode becomes visible atomically; never use replace/rename
    # with an overwrite race, or expose an empty reservation as the final file.
    os.link(partial, output, follow_symlinks=False)
    partial.unlink()


def _verify_written(path: Path, response: WeightedResponse, *, canonical: bool) -> None:
    actual = read_weighted_response(path)
    _validate(actual, canonical=canonical)
    if actual.manifest != response.manifest:
        raise ValueError("Written manifest changed")
    for field in ("row_counts", "row_sumw", "row_sumw2"):
        for fv in FVS:
            if not np.array_equal(getattr(actual, field)[fv], getattr(response, field)[fv]):
                raise ValueError(f"{fv}: written {field} changed")
    for field in ("generated_counts", "generated_sumw", "generated_sumw2"):
        if not np.array_equal(getattr(actual, field), getattr(response, field)):
            raise ValueError(f"Written {field} changed")
    for name in CHANNELS:
        if not np.array_equal(actual.counts[name], response.counts[name]):
            raise ValueError(f"{name}: written counts changed")
        for left, right in ((actual.sumw[name], response.sumw[name]), (actual.sumw2[name], response.sumw2[name])):
            if (left != right).nnz:
                raise ValueError(f"{name}: written weight moments changed")
    del actual
    with uproot.open(path, object_cache=None, array_cache=None) as root:
        for channel in CHANNELS:
            fv = channel.split("_")[0]
            folder = "Normalized_Local" if channel.endswith("_Local") else "Normalized"
            hist = root[f"{folder}/Energy_leakage_{channel}"]
            if hist.classname != "TH2D":
                raise ValueError(f"{channel}: normalized output must be TH2D")
            validate_axis_titles(hist)
            if not np.array_equal(hist.axis(0).edges(), response.x_edges) or not np.array_equal(hist.axis(1).edges(), response.y_edges):
                raise ValueError(f"{channel}: normalized axes changed")
            p, variance = hist.values(flow=True), hist.variances(flow=True)
            if variance is None:
                raise ValueError(f"{channel}: normalized errors missing")
            for start in range(0, p.shape[0], 64):
                block = slice(start, start + 64)
                expected_p, expected_v = normalized_moments(
                    response.sumw[channel][block], response.sumw2[channel][block],
                    response.row_sumw[fv][block], response.row_sumw2[fv][block])
                if not np.allclose(p[block], expected_p, rtol=2e-14, atol=0) or not np.allclose(variance[block], expected_v, rtol=2e-14, atol=0):
                    raise ValueError(f"{channel}: normalized probabilities/errors changed")
            expected_total = (response.row_sumw[fv] > 0).astype(float)
            if not np.allclose(p.sum(axis=1), expected_total, rtol=MOMENT_RTOL, atol=MOMENT_ATOL):
                raise ValueError(f"{channel}: flow-inclusive normalized row sum mismatch")


def write_weighted_response(path: str | Path, response: WeightedResponse, *, canonical: bool = True) -> None:
    """Write native schema-v2 TH2D/TH1D moments, verify, then publish exclusively.

    SumW errors are sqrt(SumW2); raw count errors are sqrt(n). SumW2 and
    RowStatus errors are explicitly zero. Normalized matrices carry marginal
    ratio errors, never proposal-count/binomial errors for unequal weights.
    """
    output = Path(path).absolute()
    _new_output(output)
    _validate(response, canonical=canonical)
    if sum(map(int, response.generated_counts)) >= EXACT_LIMIT:
        raise ValueError("Generated entries reach ROOT exact-integer limit 2**53")
    fd, name = tempfile.mkstemp(prefix=f".{output.name}.", suffix=".partial", dir=output.parent)
    partial = Path(name)
    try:
        # Recreate only our exclusively allocated temporary inode, never output.
        with os.fdopen(fd, "w+b") as stream:
            with uproot.recreate(stream) as root:
                x, y = response.x_edges, response.y_edges
                for channel in CHANNELS:
                    fv = channel.split("_")[0]
                    counts = integer_counts(response.counts[channel], channel)
                    entries = sum(map(int, response.row_counts[fv]))
                    integer_counts(np.array([entries], dtype=np.uint64), f"{channel} entries")
                    w, w2 = response.sumw[channel].toarray(), response.sumw2[channel].toarray()
                    root[f"RawProposal/Energy_leakage_{channel}"] = histogram_2d(counts, x, y, f"Proposal counts {channel}", entries=entries)
                    root[f"Weighted_Response/SumW_{channel}"] = histogram_2d(w, x, y, f"Sum of weights {channel}", w2, entries)
                    root[f"Weighted_Response/SumW2_{channel}"] = histogram_2d(w2, x, y, f"Sum of squared weights {channel}", np.zeros_like(w2), entries)
                    p, variance = normalized_moments(w, w2, response.row_sumw[fv], response.row_sumw2[fv])
                    folder = "Normalized_Local" if channel.endswith("_Local") else "Normalized"
                    root[f"{folder}/Energy_leakage_{channel}"] = histogram_2d(p, x, y, f"Weighted conditional probability {channel}", variance, entries)
                    del w, w2, p, variance, counts
                for fv in FVS:
                    for prefix, values, errors in (
                        ("Count", response.row_counts[fv], response.row_counts[fv]),
                        ("SumW", response.row_sumw[fv], response.row_sumw2[fv]),
                        ("SumW2", response.row_sumw2[fv], np.zeros_like(response.row_sumw2[fv])),
                    ):
                        root[f"Denominators/{prefix}_{fv}"] = histogram_1d(values, x, f"Selected {prefix} {fv}", errors)
                    status = row_status(x, response.row_sumw[fv], response.manifest["configuration"]["threshold_mev"])
                    root[f"RowStatus/{fv}"] = histogram_1d(status, x, f"Physical row status {fv}", np.zeros_like(status))
                for suffix, values, errors in (
                    ("Counts", response.generated_counts, response.generated_counts),
                    ("SumW", response.generated_sumw, response.generated_sumw2),
                    ("SumW2", response.generated_sumw2, np.zeros_like(response.generated_sumw2)),
                ):
                    root[f"Generated/{suffix}"] = histogram_1d(values, x, f"Generated {suffix}", errors)
                root["Metadata/manifest"] = json.dumps(response.manifest, allow_nan=False, sort_keys=True)
        _verify_written(partial, response, canonical=canonical)
        with partial.open("rb") as stream:
            os.fsync(stream.fileno())
        _publish_new(partial, output)
    finally:
        partial.unlink(missing_ok=True)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def merge_files(
    inputs: Iterable[str | Path], output: str | Path, *, expected_events: int | None = None,
    canonical: bool = True,
) -> WeightedResponse:
    """Stream files (accumulator + one incoming), audit logical N and write new.

    Production/default axes are exactly 2400 x 2400 bins over 0..12 MeV,
    including both flows. canonical=False is reserved for synthetic unit tests;
    the production reader and CLI still require canonical axes.
    """
    output = Path(output).absolute()
    _new_output(output)

    def incoming() -> Iterable[tuple[WeightedResponse, dict[str, Any]]]:
        for item in inputs:
            path = Path(item).resolve(strict=True)
            before = path.stat()
            digest = _sha256(path)
            response = read_weighted_response(path)
            after = path.stat()
            if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns):
                raise ValueError(f"Input changed during hashing/reading: {path}")
            yield response, {"input": str(path), "checksum_algorithm": "SHA256", "sha256": digest}
            del response

    merged = _merge(incoming(), canonical=canonical, require_generated_events=True,
                    expected_events=expected_events, copy_first=False)
    write_weighted_response(output, merged, canonical=canonical)
    return merged


def main(argv: list[str] | None = None) -> int:
    """Run the strict canonical campaign merge command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", action="append", required=True, type=Path, help="Independent weighted-v2 ROOT input; repeat for each file")
    parser.add_argument("--output", required=True, type=Path, help="New weighted ROOT sidecar (never overwritten)")
    parser.add_argument("--expected-events", type=int, help="Assert sum of every run's audited generated_events equals N")
    args = parser.parse_args(argv)
    try:
        merged = merge_files(args.input, args.output, expected_events=args.expected_events)
    except (ValueError, KeyError, OSError, TypeError, OverflowError) as error:
        parser.exit(2, f"merge_weighted: {error}\n")
    print(f"Created {args.output.absolute()} from {len(merged.manifest['runs'])} independent runs; logical N={merged.manifest['merge']['generated_events']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
