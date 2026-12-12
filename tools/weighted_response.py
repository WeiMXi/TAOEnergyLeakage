"""Explicit analog-v1/importance-v2 adapters and flow-preserving weight moments.

Schema-v2 raw proposal counts are audits, NEVER a probability kernel. Uncertainty
is the finite-sample self-normalized ratio approximation, conditional on a fixed
source and independent input rows; it is not full detector/source systematics.
"""
from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import uproot
from scipy import sparse

from response_io import RAW_KEYS, Response, checked_add, integer_counts, read_response, validate_axis_titles

FVS = ("FV650", "FV800")
CHANNELS = tuple(RAW_KEYS)
CANONICAL_EDGES = np.linspace(0.0, 12.0, 2401)
MOMENT_RTOL = 2e-10
MOMENT_ATOL = 2e-12


@dataclass
class WeightedResponse:
    """Validated raw moments; matrices are [X,Y], with under/overflow retained."""

    x_edges: np.ndarray
    y_edges: np.ndarray
    counts: dict[str, np.ndarray]
    sumw: dict[str, sparse.csr_matrix]
    sumw2: dict[str, sparse.csr_matrix]
    row_counts: dict[str, np.ndarray]
    row_sumw: dict[str, np.ndarray]
    row_sumw2: dict[str, np.ndarray]
    generated_counts: np.ndarray
    generated_sumw: np.ndarray
    generated_sumw2: np.ndarray
    manifest: dict[str, Any]
    adapter: str

    def effective_n(self, channel: str) -> np.ndarray:
        """Return row W²/W2, zero for empty target rows."""
        fv = channel.split("_")[0]
        return effective_n(self.row_sumw[fv], self.row_sumw2[fv])


def effective_n(sumw: np.ndarray, sumw2: np.ndarray) -> np.ndarray:
    """Calculate effective counts without filling empty target rows."""
    return np.divide(np.square(sumw), sumw2, out=np.zeros_like(sumw, dtype=float), where=sumw2 > 0)


def validate_physics(manifest: dict[str, Any]) -> None:
    """Reject missing or nonzero physics-failure diagnostics, including run logs."""
    diagnostics = manifest.get("diagnostics")
    if not isinstance(diagnostics, dict):
        raise ValueError("Missing physics diagnostics")
    for name in ("invalid_events", "energy_violations"):
        if type(diagnostics.get(name)) is not int or diagnostics[name] != 0:
            raise ValueError(f"Physics failure: diagnostics.{name} must be integer zero")
    for run in manifest.get("runs", []):
        if "diagnostics" in run:
            validate_physics({"diagnostics": run["diagnostics"]})


def validate_runs(manifest: dict[str, Any]) -> None:
    """Require independent, identifiable runs and strict finite JSON metadata."""
    runs = manifest.get("runs")
    if not isinstance(runs, list) or not runs:
        raise ValueError("runs must be nonempty")
    jobs, seeds = set(), set()
    for run in runs:
        if not isinstance(run, dict) or not isinstance(run.get("job_id"), str) or not run["job_id"]:
            raise ValueError("Every run requires job_id")
        seed = run.get("seed")
        if type(seed) is not int or seed <= 0:
            raise ValueError("Every run requires positive integer seed")
        if run["job_id"] in jobs or seed in seeds:
            raise ValueError("Duplicate job_id or seed; correlated runs cannot be merged")
        jobs.add(run["job_id"])
        seeds.add(seed)
    json.dumps(manifest, allow_nan=False)


def canonical_axes(edges: np.ndarray, name: str) -> None:
    """Require exactly the canonical 2400 bins, 0..12 MeV at 5 keV."""
    if np.shape(edges) != CANONICAL_EDGES.shape or not np.allclose(edges, CANONICAL_EDGES, rtol=0, atol=2e-12):
        raise ValueError(f"{name}: expected canonical 0..12 MeV / 5 keV axes")


def _dense(values: Any) -> np.ndarray:
    return values.toarray() if sparse.issparse(values) else np.asarray(values)


def validate_moments(counts: Any, sumw: Any, sumw2: Any, name: str = "moments") -> None:
    """Check moment support, integer counts and Cauchy bounds in bounded blocks.

    Zero-weight proposal events are legal (n>0,W=W2=0). Near-bound floating
    roundoff is tolerated; physical negative weights/squares are never clipped.
    """
    if counts.shape != sumw.shape or counts.shape != sumw2.shape:
        raise ValueError(f"{name}: moment shapes differ")
    for start in range(0, counts.shape[0], 64):
        n = integer_counts(_dense(counts[start:start + 64]), name)
        w, w2 = (_dense(v[start:start + 64]).astype(float) for v in (sumw, sumw2))
        if not np.all(np.isfinite(w)) or not np.all(np.isfinite(w2)) or np.any(w < 0) or np.any(w2 < 0):
            raise ValueError(f"{name}: weights/squares must be finite and nonnegative")
        if np.any((n == 0) & ((w != 0) | (w2 != 0))) or np.any((w == 0) != (w2 == 0)):
            raise ValueError(f"{name}: inconsistent zero-count/weight support")
        with np.errstate(over="ignore", invalid="ignore"):
            lhs, rhs = w * w, n.astype(float) * w2
        if not np.all(np.isfinite(lhs)) or not np.all(np.isfinite(rhs)):
            raise ValueError(f"{name}: moments exceed finite Cauchy arithmetic")
        if np.any(lhs > rhs + MOMENT_ATOL + MOMENT_RTOL * np.maximum(lhs, rhs)):
            raise ValueError(f"{name}: Cauchy W² <= n*W2 violated")


def validate_weighted_response(response: WeightedResponse, *, canonical: bool = True) -> None:
    """Validate all four channels, accounting, physical rows and provenance."""
    manifest = response.manifest
    version = manifest.get("schema_version")
    if type(version) is not int or version not in (1, 2):
        raise ValueError("Expected explicit schema_version 1 or 2")
    validate_physics(manifest)
    validate_runs(manifest)
    config = manifest.get("configuration")
    if not isinstance(config, dict):
        raise ValueError("Missing configuration")
    if canonical:
        canonical_axes(response.x_edges, "X")
        canonical_axes(response.y_edges, "Y")
    if not np.array_equal(response.x_edges, response.y_edges):
        raise ValueError("Input and deposited axes must match")
    if config.get("bins") != len(response.x_edges) - 1 or config.get("energy_min_mev") != response.x_edges[0] or config.get("energy_max_mev") != response.x_edges[-1]:
        raise ValueError("Configuration axes disagree")
    eta = config.get("proposal_flat_fraction", 0)
    if isinstance(eta, bool) or not isinstance(eta, (int, float)) or not np.isfinite(eta) or not 0 <= eta <= 1:
        raise ValueError("Invalid proposal_flat_fraction")
    if (version == 1 and eta != 0) or (version == 2 and eta <= 0):
        raise ValueError("Analog-v1 and importance-v2 require explicit compatible proposal eta")
    if version == 2 and not config.get("source_manifest"):
        raise ValueError("Weighted-v2 needs source_manifest provenance")
    shape = (len(response.x_edges) + 1, len(response.y_edges) + 1)
    if response.generated_counts.shape != (shape[0],):
        raise ValueError("Generated shape mismatch")
    validate_moments(response.generated_counts, response.generated_sumw, response.generated_sumw2, "Generated")
    threshold = config.get("threshold_mev")
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("Invalid threshold_mev")
    invalid = response.x_edges[1:] <= threshold
    if np.any(response.generated_counts[1:-1][invalid]):
        raise ValueError("Generated events in physically invalid X rows")
    for fv in FVS:
        n, w, w2 = response.row_counts[fv], response.row_sumw[fv], response.row_sumw2[fv]
        if n.shape != (shape[0],):
            raise ValueError("Row shape mismatch")
        validate_moments(n, w, w2, fv)
        if np.any(n > response.generated_counts):
            raise ValueError(f"{fv}: selected counts exceed generated")
        for selected, generated in ((w, response.generated_sumw), (w2, response.generated_sumw2)):
            if np.any(selected > generated + MOMENT_ATOL + MOMENT_RTOL * np.abs(generated)):
                raise ValueError(f"{fv}: selected moments exceed generated")
        for channel in (fv, fv + "_Local"):
            c, cw, cw2 = response.counts[channel], response.sumw[channel], response.sumw2[channel]
            if c.shape != shape:
                raise ValueError(f"{channel}: matrix shape mismatch")
            validate_moments(c, cw, cw2, channel)
            totals = np.asarray([sum(map(int, row)) for row in c], dtype=object)
            if not np.array_equal(totals, n):
                raise ValueError(f"{channel}: raw count row sum mismatch")
            for cells, rows in ((cw, w), (cw2, w2)):
                if not np.allclose(np.asarray(cells.sum(axis=1)).ravel(), rows, rtol=MOMENT_RTOL, atol=MOMENT_ATOL):
                    raise ValueError(f"{channel}: weighted row sum mismatch")
    if np.any(response.row_counts["FV650"] > response.row_counts["FV800"]):
        raise ValueError("FV650 counts must be a subset of FV800")
    for field in (response.row_sumw, response.row_sumw2):
        if np.any(field["FV650"] > field["FV800"] + MOMENT_ATOL + MOMENT_RTOL * np.abs(field["FV800"])):
            raise ValueError("FV650 moments must be a subset of FV800")


def _hist(root: Any, key: str, axes: tuple[np.ndarray, ...]) -> np.ndarray:
    hist = root[key]
    expected = "TH2D" if len(axes) == 2 else "TH1D"
    if hist.classname != expected:
        raise ValueError(f"{key}: expected {expected}")
    for index, edges in enumerate(axes):
        if not np.array_equal(hist.axis(index).edges(), edges):
            raise ValueError(f"{key}: axis mismatch")
    if len(axes) == 2:
        validate_axis_titles(hist)
    return hist.values(flow=True)


def _unit_adapter(response: Any) -> WeightedResponse:
    return WeightedResponse(
        response.x_edges, response.y_edges, response.counts,
        {k: sparse.csr_matrix(v, dtype=float) for k, v in response.counts.items()},
        {k: sparse.csr_matrix(v, dtype=float) for k, v in response.counts.items()},
        response.denominators, {k: v.astype(float) for k, v in response.denominators.items()},
        {k: v.astype(float) for k, v in response.denominators.items()},
        response.generated, response.generated.astype(float), response.generated.astype(float),
        response.manifest, "analog-v1-unit-counts")


def read_weighted_response(path: str | Path, *, legacy_source_theory: dict[str, Any] | None = None) -> WeightedResponse:
    """Load explicit v1/v2 adapters, rejecting proposal-v1 and unaudited legacy.

    Legacy controls require a caller-specified source theory, recorded separately;
    they are not certified as the new forward-source prediction.
    """
    with uproot.open(path) as root:
        obj = root["Metadata/manifest"]
        if obj.classname != "TObjString":
            raise ValueError("Metadata/manifest must be TObjString")
        manifest = json.loads(str(obj))
        config = manifest.get("configuration", {})
        version = manifest.get("schema_version")
        if type(version) is not int or version not in (1, 2):
            raise ValueError("Unsupported response schema")
        eta = config.get("proposal_flat_fraction", 0)
        if version == 1 and eta != 0:
            raise ValueError("Biased raw proposal cannot enter analog-v1 adapter")
        forward = config.get("generation_scope") in ("global-forward", "global") and bool(config.get("source_manifest"))
        if not forward:
            if version == 2 or legacy_source_theory is None:
                raise ValueError("Legacy response requires explicit legacy_source_theory; not a forward prediction")
            response = _unit_adapter(read_response(path))
            response.adapter = "legacy-v1-control-explicit-theory-not-certified"
            response.manifest = copy.deepcopy(response.manifest)
            response.manifest["legacy_source_theory"] = copy.deepcopy(legacy_source_theory)
            validate_weighted_response(response)
            return response
        raw = RAW_KEYS if version == 1 else {k: f"RawProposal/Energy_leakage_{k}" for k in CHANNELS}
        first = root[raw["FV650"]]
        x, y = (axis.edges() for axis in first.axes)
        canonical_axes(x, "X")
        canonical_axes(y, "Y")
        counts = {k: integer_counts(_hist(root, v, (x, y)), v) for k, v in raw.items()}
        row_counts = {k: integer_counts(_hist(root, f"Denominators/{k}" if version == 1 else f"Denominators/Count_{k}", (x,)), k) for k in FVS}
        generated = integer_counts(_hist(root, "Generated/Counts", (x,)), "Generated/Counts")
        if version == 1:
            response = _unit_adapter(Response(x, y, counts, row_counts, generated, manifest))
        else:
            response = WeightedResponse(
                x, y, counts,
                {k: sparse.csr_matrix(_hist(root, f"Weighted_Response/SumW_{k}", (x, y))) for k in CHANNELS},
                {k: sparse.csr_matrix(_hist(root, f"Weighted_Response/SumW2_{k}", (x, y))) for k in CHANNELS},
                row_counts,
                {k: _hist(root, f"Denominators/SumW_{k}", (x,)) for k in FVS},
                {k: _hist(root, f"Denominators/SumW2_{k}", (x,)) for k in FVS},
                generated, _hist(root, "Generated/SumW", (x,)), _hist(root, "Generated/SumW2", (x,)),
                manifest, "importance-v2-weight-moments")
        validate_weighted_response(response)
        for fv in FVS:
            expected = np.zeros(len(x) + 1)
            expected[1:-1] = np.where(x[1:] <= config["threshold_mev"], -1, (response.row_sumw[fv][1:-1] > 0).astype(int))
            if not np.array_equal(_hist(root, f"RowStatus/{fv}", (x,)), expected):
                raise ValueError(f"{fv}: invalid RowStatus")
        return response


def _squared_deviation_sum(cw2: sparse.csr_matrix, a: Any, mu: np.ndarray,
                           row_chunk: int = 256) -> np.ndarray:
    """Return sum_j w2_ij (A_j - mu_i)^2 without cancellation.

    The expanded algebraic form can lose many digits when the true variance is
    tiny compared with its individual terms. Here each sparse contribution is
    squared before accumulation, so all terms are nonnegative. Chunking bounds
    temporary memory for large production matrices.
    """
    dense_a = a.toarray() if sparse.issparse(a) else np.asarray(a, dtype=float)
    coo = cw2.tocoo()
    rows, cols, values = coo.row, coo.col, coo.data.astype(float)
    result = np.zeros((cw2.shape[0], dense_a.shape[1]), dtype=float)
    for start in range(0, cw2.shape[0], row_chunk):
        stop = min(start + row_chunk, cw2.shape[0])
        select = (rows >= start) & (rows < stop)
        if not np.any(select):
            continue
        row_index = rows[select] - start
        deviation = dense_a[cols[select]] - mu[rows[select]]
        block = np.zeros((stop - start, dense_a.shape[1]), dtype=float)
        np.add.at(block, row_index, values[select, None] * deviation * deviation)
        result[start:stop] = block
    return result


def fold_moments(
    sumw: Any, sumw2: Any, row_sumw: np.ndarray, row_sumw2: np.ndarray,
    amplitudes: np.ndarray, operator: Any, *, block_size: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    """Fold fixed n_i with Σn_i² Var(row ratio); block operator columns by 64.

    Window integral columns must be summed BEFORE entering this function, so
    their covariance is retained. Empty target rows are not filled. The variance
    is accumulated as nonnegative squared deviations, requiring no clamp.
    """
    w, w2, n = (np.asarray(v, float) for v in (row_sumw, row_sumw2, amplitudes))
    if w.ndim != 1 or w2.shape != w.shape or n.shape != w.shape or sumw.shape != sumw2.shape or sumw.shape[0] != len(w) or operator.shape[0] != sumw.shape[1]:
        raise ValueError("Fold shape mismatch")
    if block_size <= 0 or not np.all(np.isfinite(n)) or np.any(n < 0):
        raise ValueError("Invalid amplitudes or block_size")
    for value in (w, w2):
        if not np.all(np.isfinite(value)) or np.any(value < 0):
            raise ValueError("Invalid row moments")
    if np.any((n > 0) & (w <= 0)):
        raise ValueError("Nonzero target amplitude on an empty target row")
    cw, cw2 = (sparse.csr_matrix(value, dtype=float) for value in (sumw, sumw2))
    for matrix in (cw, cw2):
        if not np.all(np.isfinite(matrix.data)) or np.any(matrix.data < 0):
            raise ValueError("Invalid cell weight moments")
    means, variances = np.zeros(operator.shape[1]), np.zeros(operator.shape[1])
    for start in range(0, operator.shape[1], block_size):
        a = operator[:, start:start + block_size]
        values = a.data if sparse.issparse(a) else np.asarray(a)
        if not np.all(np.isfinite(values)):
            raise ValueError("Nonfinite postoperator")
        wa = _dense(cw @ a)
        mu = np.divide(wa, w[:, None], out=np.zeros_like(wa), where=w[:, None] > 0)
        numerator = _squared_deviation_sum(cw2, a, mu)
        if np.any(numerator < 0):
            raise ValueError("Negative variance from nonnegative squared deviations")
        var = np.divide(numerator, w[:, None] ** 2, out=np.zeros_like(numerator), where=w[:, None] > 0)
        means[start:start + a.shape[1]] = n @ mu
        variances[start:start + a.shape[1]] = np.square(n) @ var
    if not np.all(np.isfinite(means)) or not np.all(np.isfinite(variances)):
        raise ValueError("Nonfinite folded moments")
    return means, variances


def merge_moments(responses: list[WeightedResponse], *, canonical: bool = True) -> WeightedResponse:
    """Add independent raw moments then validate; never average kernels.

    Exact schema/configuration equality includes source hashes, mass, angular,
    proposal and G4 configuration. Run statistics live only in held runs.
    """
    if not responses:
        raise ValueError("No responses to merge")
    for response in responses:
        validate_weighted_response(response, canonical=canonical)
    first = responses[0]
    for other in responses[1:]:
        if other.manifest["schema_version"] != first.manifest["schema_version"] or other.manifest["configuration"] != first.manifest["configuration"] or other.adapter != first.adapter:
            raise ValueError("Merge requires identical schema/configuration/source/proposal/physics")
        if not np.array_equal(other.x_edges, first.x_edges) or not np.array_equal(other.y_edges, first.y_edges):
            raise ValueError("Merge axes mismatch")
        if other.manifest.get("legacy_source_theory") != first.manifest.get("legacy_source_theory"):
            raise ValueError("Legacy source-theory mismatch")
    result = copy.deepcopy(first)
    result.manifest["runs"] = [copy.deepcopy(run) for response in responses for run in response.manifest["runs"]]
    validate_runs(result.manifest)  # reject duplicates before changing moments
    for other in responses[1:]:
        for name in CHANNELS:
            checked_add(result.counts[name], other.counts[name], name)
            result.sumw[name] = result.sumw[name] + other.sumw[name]
            result.sumw2[name] = result.sumw2[name] + other.sumw2[name]
        for name in FVS:
            checked_add(result.row_counts[name], other.row_counts[name], name)
            result.row_sumw[name] += other.row_sumw[name]
            result.row_sumw2[name] += other.row_sumw2[name]
        checked_add(result.generated_counts, other.generated_counts, "Generated")
        result.generated_sumw += other.generated_sumw
        result.generated_sumw2 += other.generated_sumw2
    # Keep arbitrary extrema/statistics in their original input provenance, not
    # a misleading first-run summary or a sum of nonadditive integer extrema.
    result.manifest["diagnostics"] = {"invalid_events": 0, "energy_violations": 0}
    if all(type(r.manifest["diagnostics"].get("events")) is int for r in responses):
        result.manifest["diagnostics"]["events"] = sum(r.manifest["diagnostics"]["events"] for r in responses)
    result.manifest["moments_merge"] = {
        "method": "sum raw counts/W/W2 before ratios", "inputs": len(responses),
        "original_run_statistics": [
            {"runs": copy.deepcopy(r.manifest["runs"]), "diagnostics": copy.deepcopy(r.manifest["diagnostics"])}
            for r in responses
        ],
        "nonadditive_diagnostics": "held only in original_run_statistics; not averaged, summed or retained as misleading merged extrema",
    }
    validate_weighted_response(result, canonical=canonical)
    return result
