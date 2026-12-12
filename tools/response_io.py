"""Flow-preserving ROOT schema-v1 I/O for TAO positron leakage counts.

Arrays use [input, deposited] order, including both flow bins. Only raw counts,
denominators and generated counts are loaded; normalized matrices are derived.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import uproot
from uproot.writing.identify import to_TAxis, to_TH1x, to_TH2x

FVS = (650, 800)
RAW_KEYS = {
    "FV650": "Detector_Response/Energy_leakage_FV650",
    "FV800": "Detector_Response/Energy_leakage_FV800",
    "FV650_Local": "Diagnostic/Energy_leakage_FV650_Local",
    "FV800_Local": "Diagnostic/Energy_leakage_FV800_Local",
}
EXACT_LIMIT = 2**53
X_TITLE = "T_e+ + 2 m_e (MeV)"
Y_TITLE = "Edep (MeV)"


@dataclass
class Response:
    """Validated raw response and manifest, with flow-inclusive uint64 counts."""

    x_edges: np.ndarray
    y_edges: np.ndarray
    counts: dict[str, np.ndarray]
    denominators: dict[str, np.ndarray]
    generated: np.ndarray
    manifest: dict[str, Any]


def validate_edges(edges: np.ndarray, name: str) -> np.ndarray:
    """Require finite, strictly increasing one-dimensional bin edges."""
    edges = np.asarray(edges, dtype=np.float64)
    if edges.ndim != 1 or edges.size < 2 or not np.all(np.isfinite(edges)) or not np.all(np.diff(edges) > 0):
        raise ValueError(f"{name}: edges must be finite and strictly increasing")
    return edges


def integer_counts(values: np.ndarray, name: str) -> np.ndarray:
    """Check integer counts before conversion, rejecting inexact ROOT doubles."""
    values = np.asarray(values)
    for start in range(0, values.shape[0], 64):
        block = values[start : start + 64]
        if (not np.all(np.isfinite(block)) or np.any(block < 0)
                or np.any(block >= EXACT_LIMIT) or np.any(block != np.floor(block))):
            raise ValueError(f"{name}: counts must be nonnegative integers strictly below 2**53")
    return values.astype(np.uint64, copy=False)


def checked_add(left: np.ndarray, right: np.ndarray, name: str) -> None:
    """Add uint64 counts in place, rejecting overflow and inexact ROOT output."""
    if left.shape != right.shape or np.any(right >= EXACT_LIMIT) or np.any(left >= EXACT_LIMIT):
        raise ValueError(f"{name}: incompatible or oversized counts")
    if np.any(right >= EXACT_LIMIT - left):
        raise ValueError(f"{name}: sum reaches ROOT exact-integer limit 2**53")
    np.add(left, right, out=left)


def row_status(edges: np.ndarray, denominator: np.ndarray, threshold: float) -> np.ndarray:
    """Return -1 invalid, 0 physical-unsampled, 1 sampled; flow rows are 0."""
    status = np.zeros(len(edges) + 1, dtype=np.int32)
    status[1:-1] = np.where(edges[1:] <= threshold, -1, np.where(denominator[1:-1] > 0, 1, 0))
    return status


def normalize(counts: np.ndarray, denominator: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Calculate probabilities and marginal p(1-p)/N variances including flow."""
    probability = np.zeros(counts.shape, dtype=np.float64)
    divisor = denominator[:, None]
    np.divide(counts, divisor, out=probability, where=divisor > 0)
    variance = probability * (1.0 - probability)
    np.divide(variance, divisor, out=variance, where=divisor > 0)
    return probability, variance


def validate_response(response: Response) -> None:
    """Validate the schema, axes, manifests and flow-inclusive event accounting."""
    manifest = response.manifest
    if type(manifest.get("schema_version")) is not int or manifest["schema_version"] != 1:
        raise ValueError("Only schema_version 1 is supported")
    config = manifest.get("configuration")
    if not isinstance(config, dict):
        raise ValueError("Missing configuration object")
    required = ("bins", "energy_min_mev", "energy_max_mev", "threshold_mev", "scoring", "energy_sampling", "source")
    if any(key not in config for key in required):
        raise ValueError("Missing required configuration fields")
    x = validate_edges(response.x_edges, "input")
    y = validate_edges(response.y_edges, "deposited")
    if not np.array_equal(x, y):
        raise ValueError("Schema-v1 input/output axes must be identical")
    if type(config["bins"]) is not int or config["bins"] != len(x) - 1:
        raise ValueError("configuration bins do not match axes")
    if config["energy_min_mev"] != x[0] or config["energy_max_mev"] != x[-1]:
        raise ValueError("configuration range does not match axes")
    threshold = config["threshold_mev"]
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("Invalid physical threshold")
    runs = manifest.get("runs")
    if not isinstance(runs, list) or not runs:
        raise ValueError("runs must be a nonempty list")
    jobs, seeds = set(), set()
    for run in runs:
        if not isinstance(run, dict) or not isinstance(run.get("job_id"), str) or not run["job_id"]:
            raise ValueError("Each run needs a nonempty job_id")
        seed = run.get("seed")
        if type(seed) is not int or seed <= 0:
            raise ValueError("Each run needs a positive integer seed")
        if run["job_id"] in jobs or seed in seeds:
            raise ValueError("Duplicate job_id or seed: correlated random streams are not mergeable")
        jobs.add(run["job_id"])
        seeds.add(seed)
    shape = (len(x) + 1, len(y) + 1)
    response.generated = integer_counts(response.generated, "Generated/Counts")
    if response.generated.shape != (shape[0],):
        raise ValueError("Generated shape mismatch")
    for fv in FVS:
        name = f"FV{fv}"
        denom = integer_counts(response.denominators[name], name)
        response.denominators[name] = denom
        if denom.shape != (shape[0],):
            raise ValueError(f"{name}: denominator shape mismatch")
        if np.any(denom > response.generated):
            raise ValueError(f"{name}: selected count exceeds generated count")
        invalid = x[1:] <= threshold
        if np.any(denom[1:-1][invalid]) or np.any(response.generated[1:-1][invalid]):
            raise ValueError("Nonzero counts in physically invalid input bins")
        if denom[0] or denom[-1] or response.generated[0] or response.generated[-1]:
            raise ValueError("Schema-v1 generated input must lie in regular bins")
        for key in (name, name + "_Local"):
            matrix = integer_counts(response.counts[key], key)
            response.counts[key] = matrix
            if matrix.shape != shape:
                raise ValueError(f"{key}: matrix shape/orientation mismatch")
            # Python-int accumulation avoids uint64 reduction overflow on adversarial input.
            for row, expected in zip(matrix, denom):
                if sum(map(int, row)) != int(expected):
                    raise ValueError(f"{key}: flow-inclusive row sum differs from denominator")
    if np.any(response.denominators["FV650"] > response.denominators["FV800"]):
        raise ValueError("FV650 selected sample must be a subset of FV800")
    json.dumps(manifest, allow_nan=False)


def _axis_title(histogram: Any, axis: int) -> str:
    return str(histogram.axis(axis).member("fTitle"))


def validate_axis_titles(histogram: Any) -> None:
    """Reject reversed/unknown axes; titles must identify input and deposit MeV."""
    x_title = _axis_title(histogram, 0).lower()
    y_title = _axis_title(histogram, 1).lower()
    if "mev" not in x_title or "mev" not in y_title or not any(token in x_title for token in ("t_", "e+", "input", "prompt")):
        raise ValueError("X axis must identify positron input energy in MeV")
    if not any(token in y_title for token in ("edep", "deposit")):
        raise ValueError("Y axis must identify deposited energy in MeV")


def read_response(path: str | Path) -> Response:
    """Read only the four raw matrices, selected/generated counts and metadata."""
    with uproot.open(path) as root:
        obj = root["Metadata/manifest"]
        if obj.classname != "TObjString":
            raise ValueError("Metadata/manifest must be TObjString")
        manifest = json.loads(str(obj))
        matrices = {}
        x_edges = y_edges = None
        for name, key in RAW_KEYS.items():
            histogram = root[key]
            if histogram.classname != "TH2D":
                raise ValueError(f"{key}: schema-v1 raw counts must be TH2D")
            validate_axis_titles(histogram)
            x, y = (validate_edges(axis.edges(), key) for axis in histogram.axes)
            if x_edges is None:
                x_edges, y_edges = x, y
            elif not np.array_equal(x_edges, x) or not np.array_equal(y_edges, y):
                raise ValueError("Matrices have different axes")
            matrices[name] = integer_counts(histogram.values(flow=True), key)
        denominators = {}
        for name in ("FV650", "FV800", "Generated"):
            key = f"Denominators/{name}" if name != "Generated" else "Generated/Counts"
            hist = root[key]
            if not np.array_equal(hist.axis().edges(), x_edges):
                raise ValueError(f"{key}: axis mismatch")
            denominators[name] = integer_counts(hist.values(flow=True), key)
        response = Response(x_edges, y_edges, matrices, {name: denominators[name] for name in ("FV650", "FV800")},
                            denominators["Generated"], manifest)
        validate_response(response)
        for fv in FVS:
            hist = root[f"RowStatus/FV{fv}"]
            actual = hist.values(flow=True)
            expected = row_status(x_edges, response.denominators[f"FV{fv}"], manifest["configuration"]["threshold_mev"])
            if not np.array_equal(hist.axis().edges(), x_edges) or not np.array_equal(actual, expected):
                raise ValueError(f"FV{fv}: invalid row status/threshold or status axis")
        return response


def _axis(edges: np.ndarray, title: str, name: str) -> Any:
    return to_TAxis(name, title, len(edges) - 1, float(edges[0]), float(edges[-1]), edges.astype(np.float64))


def histogram_1d(values: np.ndarray, edges: np.ndarray, title: str, variance: np.ndarray | None = None) -> Any:
    """Build a titled TH1D retaining both flow bins and explicit variances."""
    data = values.astype(np.float64)
    var = data if variance is None else np.asarray(variance, dtype=np.float64)
    centers = (edges[:-1] + edges[1:]) / 2
    return to_TH1x(None, title, data, float(data.sum()), float(data.sum()), float(var.sum()),
                   float(data[1:-1] @ centers), float(data[1:-1] @ centers**2), var,
                   _axis(edges, X_TITLE, "xaxis"), fYaxis=to_TAxis("yaxis", "Events", 1, 0.0, 1.0))


def histogram_2d(values: np.ndarray, x: np.ndarray, y: np.ndarray, title: str,
                 variance: np.ndarray | None = None, entries: int | None = None) -> Any:
    """Build TH2D; ROOT global-bin storage is y-outer, x-inner (transpose)."""
    data = values.astype(np.float64, copy=False).T.reshape(-1)
    var = data if variance is None else np.asarray(variance, dtype=np.float64).T.reshape(-1)
    # Statistics are regular-bin moments, while fEntries counts selected events including flow.
    regular = values[1:-1, 1:-1]
    xc, yc = (x[:-1] + x[1:]) / 2, (y[:-1] + y[1:]) / 2
    rx, ry = regular.sum(axis=1), regular.sum(axis=0)
    return to_TH2x(None, title, data, float(data.sum() if entries is None else entries), float(regular.sum()),
                   float(var.sum()), float(rx @ xc), float(rx @ xc**2), float(ry @ yc), float(ry @ yc**2),
                   float(xc @ regular @ yc), var, _axis(x, X_TITLE, "xaxis"), _axis(y, Y_TITLE, "yaxis"))


def write_response(path: str | Path, response: Response) -> None:
    """Write a new schema-v1 ROOT file exclusively; never replace an existing file."""
    validate_response(response)
    with uproot.create(path) as root:
        for name, key in RAW_KEYS.items():
            fv = name.split("_")[0]
            counts = response.counts[name]
            denom = response.denominators[fv]
            entries = sum(map(int, denom))
            root[key] = histogram_2d(counts, response.x_edges, response.y_edges,
                                     f"Raw deposited-energy counts {name}", entries=entries)
            probability, variance = normalize(counts, denom)
            folder = "Normalized_Local" if name.endswith("_Local") else "Normalized"
            root[f"{folder}/{key.rsplit('/', 1)[-1]}"] = histogram_2d(
                probability, response.x_edges, response.y_edges, f"Flow-inclusive probability {name}", variance, entries)
            del probability, variance
        for fv, denom in response.denominators.items():
            root[f"Denominators/{fv}"] = histogram_1d(denom, response.x_edges, f"Selected events {fv}")
            status = row_status(response.x_edges, denom, response.manifest["configuration"]["threshold_mev"])
            root[f"RowStatus/{fv}"] = histogram_1d(status, response.x_edges, f"Physical row status {fv}", np.zeros_like(status))
        root["Generated/Counts"] = histogram_1d(response.generated, response.x_edges, "Generated events")
        root["Metadata/manifest"] = json.dumps(response.manifest, allow_nan=False, sort_keys=True)
