"""Fail-closed, flow-preserving production coincidence matrix I/O.

The Selected kernel is conditional on PassAll, not an efficiency-inclusive
kernel. Matrices are [input, deposited]; both ROOT flow bins remain present.
ROOT objects are read one at a time without uproot caches and retained as CSR.
"""
from __future__ import annotations

import copy
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import uproot
from scipy import sparse

from coincidence_response import CUTS, ENERGY_TOLERANCE_MEV, _reject_constant, _unique_object
from merge_weighted import _new_output, _publish_new, normalized_moments
from response_io import EXACT_LIMIT, histogram_1d, histogram_2d, integer_counts, validate_axis_titles
from weighted_response import CANONICAL_EDGES, MOMENT_ATOL, MOMENT_RTOL, canonical_axes, validate_moments

SCHEMA = "tao-coincidence-matrices-v1"
STAGES = ("Pre", "Selected")
OPTIONAL_STAGES = ("Pre_FV650", "Selected_FV650")
STAGE_NORMALIZED_KEYS = {
    "Pre": "Preselection/Energy_leakage_FV800",
    "Selected": "Normalized/Energy_leakage_FV800",
    "Pre_FV650": "Preselection/Energy_leakage_FV650",
    "Selected_FV650": "Normalized/Energy_leakage_FV650",
}
STAGE_ROW_STATUS_ALIASES = {
    "Pre": ("RowStatus/Pre", "RowStatus/Pre_FV800"),
    "Selected": ("RowStatus/Selected", "RowStatus/FV800"),
    "Pre_FV650": ("RowStatus/Pre_FV650",),
    "Selected_FV650": ("RowStatus/Selected_FV650", "RowStatus/FV650"),
}
CUTFLOW_LABELS = ("generated", "pre", "hasCapture", "time", "distance", "energy", "passall")
MAX_SHARD_EVENTS = 1_000_000
FINAL_EVENTS = 100_000_000
FAILURE_COUNTERS = ("invalid_events", "transport_violations", "capture_model_violations")
MAXIMA = ("max_abs_transport_residual_mev", "max_abs_capture_model_residual_mev", "max_abs_physical_residual_mev")


@dataclass
class CoincidenceMatrices:
    """Validated sparse cell moments and small, dense flow-inclusive row moments.

    stages[stage] has count/w/w2 CSR matrices and row_count/row_w/row_w2 arrays.
    generated has count/w/w2 arrays. diagnostics has Cutflow and Status moment
    dictionaries; optional histogram triplets retain their original axes/labels.
    """

    manifest: dict[str, Any]
    stages: dict[str, dict[str, Any]]
    generated: dict[str, np.ndarray]
    diagnostics: dict[str, dict[str, Any]]
    x_edges: np.ndarray
    y_edges: np.ndarray
    path: Path | None = None

    @property
    def diagnostic_moments(self) -> dict[str, dict[str, Any]]:
        """Expose the diagnostic moments under the descriptive API alias."""
        return self.diagnostics


def _identity(value: Any) -> str:
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))


def runs(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    """Return explicit independent run records or the single shard's identity."""
    result = manifest.get("runs")
    if result is None:
        result = [{key: copy.deepcopy(manifest[key]) for key in ("job_id", "seed", "generated_events", "diagnostics")}]
    if not isinstance(result, list) or not result:
        raise ValueError("runs must be a nonempty list")
    jobs, seeds = set(), set()
    total = 0
    for run in result:
        if not isinstance(run, dict) or not isinstance(run.get("job_id"), str) or not run["job_id"]:
            raise ValueError("Each run requires nonempty job_id")
        seed, n = run.get("seed"), run.get("generated_events")
        if type(seed) is not int or seed <= 0:
            raise ValueError("Each run requires positive integer seed")
        if type(n) is not int or not 0 < n <= MAX_SHARD_EVENTS:
            raise ValueError("Each independent shard must have 1..1M generated_events")
        if run["job_id"] in jobs or seed in seeds:
            raise ValueError("Duplicate job_id or seed: correlated streams")
        jobs.add(run["job_id"])
        seeds.add(seed)
        total += n
        _scientific(run.get("diagnostics"))
    if total != manifest["generated_events"]:
        raise ValueError("runs generated_events differ from manifest total")
    return result


def _scientific(diag: Any) -> None:
    if not isinstance(diag, dict) or diag.get("scientific_valid") is not True:
        raise ValueError("diagnostics.scientific_valid must be true")
    for key in FAILURE_COUNTERS:
        if type(diag.get(key)) is not int or diag[key] != 0:
            raise ValueError(f"diagnostics.{key} must be integer zero")
    if diag.get("neutron_processes_verified") is not True:
        raise ValueError("Neutron processes must be verified")
    for key in MAXIMA:
        value = diag.get(key)
        if type(value) not in (int, float) or not np.isfinite(value) or not 0 <= value < ENERGY_TOLERANCE_MEV:
            raise ValueError(f"diagnostics.{key} must be finite and strictly below 1 keV")
    for key, value in diag.items():
        if key.startswith("max_abs_") and key.endswith("_mev"):
            if type(value) not in (int, float) or not np.isfinite(value) or not 0 <= value < ENERGY_TOLERANCE_MEV:
                raise ValueError(f"diagnostics.{key} exceeds strict 1 keV gate")


def validate_manifest(manifest: dict[str, Any], expected_events: int | None = None) -> None:
    """Validate exact production/cut/source settings and hard scientific gates."""
    if not isinstance(manifest, dict) or manifest.get("schema") != SCHEMA:
        raise ValueError(f"Expected schema {SCHEMA}")
    _identity(manifest)
    n = manifest.get("generated_events")
    if type(n) is not int or not 0 < n < EXACT_LIMIT:
        raise ValueError("generated_events must be a positive exact integer")
    if expected_events is not None:
        if type(expected_events) is not int or expected_events <= 0:
            raise ValueError("expected_events must be a positive integer")
        if n != expected_events:
            raise ValueError(f"Expected {expected_events} events, got {n}")
    config, cuts = manifest.get("configuration"), manifest.get("cuts")
    if not isinstance(config, dict) or not isinstance(cuts, dict) or not isinstance(manifest.get("source_manifest"), dict):
        raise ValueError("Missing configuration/cuts/source_manifest objects")
    fixed = {"production_matrices": True, "ls_composition": "gdls", "neutrino_source": "cylinder",
             "density_g_cm3": .916, "gd_mass_fraction": .001, "proposal_flat_fraction": .5,
             "prompt_window_ns": 200, "transport_horizon_ns": 200000,
             "core_center_mm": [-43200, 0, 0], "core_radius_mm": 1850, "core_height_mm": 4200,
             "ls_radius_mm": 900, "source_radius_mm": 800, "world_radius_mm": 1200}
    for key, expected in fixed.items():
        value = config.get(key)
        if value != expected or (isinstance(expected, bool) and type(value) is not bool) or (not isinstance(expected, bool) and isinstance(value, bool)):
            raise ValueError(f"Unexpected production configuration.{key}")
    for key, expected in CUTS.items():
        value = cuts.get(key)
        if value != expected or (isinstance(expected, bool) and type(value) is not bool) or (not isinstance(expected, bool) and isinstance(value, bool)):
            raise ValueError(f"Unexpected strict cut {key}")
    for key in ("density_g_cm3", "material_temperature_kelvin", "gd_mass_fraction"):
        value = config.get(key)
        if type(value) not in (int, float) or not np.isfinite(value) or value <= 0:
            raise ValueError(f"Invalid configuration.{key}")
    eta = config.get("proposal_flat_fraction")
    if type(eta) not in (int, float) or not 0 < eta <= 1:
        raise ValueError("Invalid proposal_flat_fraction")
    fractions = config.get("ls_element_mass_fractions")
    if not isinstance(fractions, dict) or not fractions or any(type(v) not in (int, float) or not np.isfinite(v) or v <= 0 for v in fractions.values()):
        raise ValueError("Missing positive material mass fractions")
    if not np.isclose(sum(fractions.values()), 1, rtol=0, atol=1e-10):
        raise ValueError("Material mass fractions must sum to one")
    _scientific(manifest.get("diagnostics"))
    runs(manifest)


def _subset(child: Any, parent: Any, name: str, *, counts: bool = False) -> None:
    for start in range(0, child.shape[0], 64):
        a, b = child[start:start + 64], parent[start:start + 64]
        a = a.toarray() if sparse.issparse(a) else np.asarray(a)
        b = b.toarray() if sparse.issparse(b) else np.asarray(b)
        tolerance = 0 if counts else MOMENT_ATOL + MOMENT_RTOL * np.abs(b)
        if np.any(a > b + tolerance) or np.any((b == 0) & (a != 0)):
            raise ValueError(f"{name}: Selected/subset moments exceed parent")


def _validate_remainder(parent: dict[str, Any], child: dict[str, Any], name: str) -> None:
    """Check that nested moments leave a realizable nonnegative event sample."""
    differences = []
    for k in ("count", "w", "w2"):
        a, b = parent[k], child[k]
        if k == "count":
            a, b = a.astype(np.int64), b.astype(np.int64)
        difference = a - b
        if k != "count":
            # The caller already checked the strict subset bound with the
            # standard floating accumulation tolerance.
            if sparse.issparse(difference):
                difference.data[difference.data < 0] = 0
                difference.eliminate_zeros()
            else:
                difference = np.maximum(difference, 0)
        differences.append(difference)
    validate_moments(*differences, name)


def _total(values: Any) -> int | float:
    if sparse.issparse(values):
        values = values.data
    return sum(map(int, np.asarray(values).ravel())) if np.asarray(values).dtype.kind in "iu" else float(np.asarray(values).sum())


def validate_matrices(response: CoincidenceMatrices, expected_events: int | None = None) -> None:
    """Audit cell/row moments, nesting, flows, exact logical N and diagnostics."""
    validate_manifest(response.manifest, expected_events)
    canonical_axes(response.x_edges, "X")
    canonical_axes(response.y_edges, "Y")
    if not np.array_equal(response.x_edges, response.y_edges):
        raise ValueError("X/Y axes differ")
    shape = (2402, 2402)
    g = response.generated
    if any(np.shape(g[k]) != (2402,) for k in ("count", "w", "w2")):
        raise ValueError("Generated shape mismatch")
    validate_moments(g["count"], g["w"], g["w2"], "Generated")
    if _total(g["count"]) != response.manifest["generated_events"]:
        raise ValueError("Generated total differs from manifest exact N")
    active_stages = list(STAGES) + [s for s in OPTIONAL_STAGES if s in response.stages]
    if any(s in response.stages for s in OPTIONAL_STAGES) and not all(s in response.stages for s in OPTIONAL_STAGES):
        raise ValueError("Pre_FV650 and Selected_FV650 must both be present when FV650 stages are enabled")
    for stage in active_stages:
        data = response.stages[stage]
        if any(data[k].shape != shape for k in ("count", "w", "w2")):
            raise ValueError(f"{stage}: cell shape mismatch")
        if any(np.shape(data[f"row_{k}"]) != (2402,) for k in ("count", "w", "w2")):
            raise ValueError(f"{stage}: row shape mismatch")
        validate_moments(*(data[k] for k in ("count", "w", "w2")), stage)
        validate_moments(*(data[f"row_{k}"] for k in ("count", "w", "w2")), stage + " rows")
        for k in ("count", "w", "w2"):
            row = np.asarray(data[k].sum(axis=1)).ravel()
            if k == "count":
                if _total(data[k]) >= EXACT_LIMIT or not np.array_equal(row, data["row_count"]):
                    raise ValueError(f"{stage}: flow-inclusive count row identities fail")
            elif not np.allclose(row, data[f"row_{k}"], rtol=MOMENT_RTOL, atol=MOMENT_ATOL):
                raise ValueError(f"{stage}: flow-inclusive {k} row identities fail")
            _subset(data[f"row_{k}"], g[k], f"{stage} generated {k}", counts=k == "count")
        _validate_remainder(g, {k: data[f"row_{k}"] for k in ("count", "w", "w2")}, f"Generated minus {stage}")
    pre, selected = (response.stages[k] for k in STAGES)
    for k in ("count", "w", "w2"):
        _subset(selected[k], pre[k], f"cells {k}", counts=k == "count")
        _subset(selected[f"row_{k}"], pre[f"row_{k}"], f"rows {k}", counts=k == "count")
    for prefix in ("", "row_"):
        _validate_remainder({k: pre[prefix + k] for k in ("count", "w", "w2")},
                            {k: selected[prefix + k] for k in ("count", "w", "w2")},
                            "Pre minus Selected " + prefix)
    if "Pre_FV650" in response.stages:
        pre650, sel650 = response.stages["Pre_FV650"], response.stages["Selected_FV650"]
        for k in ("count", "w", "w2"):
            _subset(sel650[k], pre650[k], f"FV650 cells {k}", counts=k == "count")
            _subset(sel650[f"row_{k}"], pre650[f"row_{k}"], f"FV650 rows {k}", counts=k == "count")
            _subset(pre650[k], pre[k], f"Pre_FV650 vs Pre cells {k}", counts=k == "count")
            _subset(sel650[k], selected[k], f"Selected_FV650 vs Selected cells {k}", counts=k == "count")
        for prefix in ("", "row_"):
            _validate_remainder({k: pre650[prefix + k] for k in ("count", "w", "w2")},
                                {k: sel650[prefix + k] for k in ("count", "w", "w2")},
                                "Pre_FV650 minus Selected_FV650 " + prefix)
            _validate_remainder({k: pre[prefix + k] for k in ("count", "w", "w2")},
                                {k: pre650[prefix + k] for k in ("count", "w", "w2")},
                                "Pre minus Pre_FV650 " + prefix)
            _validate_remainder({k: selected[prefix + k] for k in ("count", "w", "w2")},
                                {k: sel650[prefix + k] for k in ("count", "w", "w2")},
                                "Selected minus Selected_FV650 " + prefix)
    for name, d in response.diagnostics.items():
        validate_moments(*(d[k] for k in ("count", "w", "w2")), name)
    cf, status = response.diagnostics["Cutflow"], response.diagnostics["Status"]
    for k in ("count", "w", "w2"):
        a = cf[k]
        if a.shape != (9,) or a[0] != 0 or a[-1] != 0:
            raise ValueError("Cutflow must have seven bins and empty flows")
        _subset(a[2:-1], a[1:-2], "cumulative cutflow " + k, counts=k == "count")
        for index, data, prefix in ((1, g, ""), (2, pre, "row_"), (7, selected, "row_")):
            expected = _total(data[prefix + k])
            if not (a[index] == expected if k == "count" else np.isclose(a[index], expected, rtol=MOMENT_RTOL, atol=MOMENT_ATOL)):
                raise ValueError(f"Cutflow {k} population mismatch")
        a = status[k]
        if a.shape != (7,) or a[0] != 0 or a[-1] != 0 or a[5] != 0:
            raise ValueError("Status must have five codes, empty flows and zero unknown nuclear Q")
        expected = _total(g[k])
        if not (a.sum() == expected if k == "count" else np.isclose(a.sum(), expected, rtol=MOMENT_RTOL, atol=MOMENT_ATOL)):
            raise ValueError(f"Status {k} total differs from generated")
    diag = response.manifest["diagnostics"]
    for key, index in (("missing_captures", 2), ("multiple_captures", 4)):
        if key in diag and (type(diag[key]) is not int or diag[key] != int(status["count"][index])):
            raise ValueError(f"diagnostics.{key} disagrees with Status")


def _hist(root: Any, key: str, dimensions: int, edges: np.ndarray | None = None) -> Any:
    if key not in root:
        raise ValueError(f"Missing {key}")
    hist = root[key]
    if hist.classname != ("TH2D" if dimensions == 2 else "TH1D"):
        raise ValueError(f"{key}: expected native TH{dimensions}D")
    if edges is not None:
        for axis in hist.axes:
            if not np.array_equal(axis.edges(), edges):
                raise ValueError(f"{key}: axis mismatch")
    if dimensions == 2:
        validate_axis_titles(hist)
    return hist


def read_matrices(path: str | Path, expected_events: int | None = None) -> CoincidenceMatrices:
    """Read and scientifically validate a production shard/merge, never TTrees.

    This is the runner's basic fail-closed validator. Receipt/external source hash
    handling belongs to the runner; merge_files hashes files and supplied receipts.
    """
    path = Path(path)
    with uproot.open(path, object_cache=None, array_cache=None) as root:
        for key, cls in root.classnames(recursive=True).items():
            if cls.startswith("TTree") or "RNTuple" in cls or key.split(";")[0] in ("Events", "Captures"):
                raise ValueError("Production matrix file must not contain event/capture trees")
        if "Metadata/manifest" not in root or root["Metadata/manifest"].classname != "TObjString":
            raise ValueError("Expected Metadata/manifest TObjString JSON")
        manifest = json.loads(str(root["Metadata/manifest"]), parse_constant=_reject_constant, object_pairs_hook=_unique_object)
        validate_manifest(manifest, expected_events)
        first = _hist(root, "RawProposal/Pre", 2)
        x, y = (axis.edges() for axis in first.axes)
        canonical_axes(x, "X")
        canonical_axes(y, "Y")
        del first
        stages = {}
        present_optional = [s for s in OPTIONAL_STAGES if f"RawProposal/{s}" in root]
        if present_optional and len(present_optional) != len(OPTIONAL_STAGES):
            raise ValueError("Pre_FV650 and Selected_FV650 must both be present in ROOT")
        active_stages = list(STAGES) + present_optional
        for stage in active_stages:
            d = {}
            for name, key in (("count", f"RawProposal/{stage}"), ("w", f"Weighted_Response/SumW_{stage}"), ("w2", f"Weighted_Response/SumW2_{stage}")):
                hist = _hist(root, key, 2, x)
                values = hist.values(flow=True)
                if name == "count":
                    values = integer_counts(values, key)
                elif not np.all(np.isfinite(values)) or np.any(values < 0):
                    raise ValueError(f"{key}: negative/nonfinite moments")
                d[name] = sparse.csr_matrix(values)
                del hist, values
            for name, prefix in (("count", "Count"), ("w", "SumW"), ("w2", "SumW2")):
                key = f"Denominators/{prefix}_{stage}"
                values = _hist(root, key, 1, x).values(flow=True)
                d[f"row_{name}"] = integer_counts(values, key) if name == "count" else values.copy()
            stages[stage] = d
        generated = {}
        for name, suffix in (("count", "Counts"), ("w", "SumW"), ("w2", "SumW2")):
            key = f"Generated/{suffix}"
            values = _hist(root, key, 1, x).values(flow=True)
            generated[name] = integer_counts(values, key) if name == "count" else values.copy()
        diagnostics = {}
        names = {"Cutflow", "Status"}
        for key in root.keys(recursive=True, cycle=False):
            if key.startswith("Diagnostic/") and key.endswith("_Count"):
                name = key[len("Diagnostic/"):-len("_Count")]
                if f"Diagnostic/{name}_SumW" in root and f"Diagnostic/{name}_SumW2" in root:
                    names.add(name)
        for name in sorted(names):
            d = {}
            for moment, suffix in (("count", "Count"), ("w", "SumW"), ("w2", "SumW2")):
                key = f"Diagnostic/{name}_{suffix}"
                # Explicit status W/W2 aliases from the documented schema are
                # accepted as well as the C++ writer's SumW/SumW2 spelling.
                if name == "Status" and key not in root and moment != "count":
                    key = f"Diagnostic/Status_{'W' if moment == 'w' else 'W2'}"
                hist = _hist(root, key, 1)
                edges = hist.axis().edges()
                if "edges" in d and not np.array_equal(edges, d["edges"]):
                    raise ValueError(f"{name}: diagnostic axes mismatch")
                d["edges"] = edges
                labels = hist.axis().labels()
                if name == "Cutflow" and tuple(labels or ()) != CUTFLOW_LABELS:
                    raise ValueError("Cutflow labels must match strict seven-stage contract")
                if name == "Status" and not np.array_equal(edges, np.arange(6, dtype=float)):
                    raise ValueError("Status axis must encode codes 0..4")
                if name == "Cutflow" and not np.array_equal(edges, np.arange(8, dtype=float)):
                    raise ValueError("Cutflow axis must have seven unit bins")
                d["labels"] = labels
                values = hist.values(flow=True)
                d[moment] = integer_counts(values, key) if moment == "count" else values.copy()
                if name == "Status" and moment != "count":
                    alias = f"Diagnostic/Status_{'W' if moment == 'w' else 'W2'}"
                    if alias in root and alias != key:
                        other = _hist(root, alias, 1, edges).values(flow=True)
                        if not np.array_equal(other, d[moment]):
                            raise ValueError("Status diagnostic moment aliases disagree")
            diagnostics[name] = d
        response = CoincidenceMatrices(manifest, stages, generated, diagnostics, x, y, path.resolve())
        validate_matrices(response, expected_events)
        for stage in active_stages:
            key = STAGE_NORMALIZED_KEYS[stage]
            hist = _hist(root, key, 2, x)
            raw_variance = np.asarray(hist.member("fSumw2"), dtype=float)
            if raw_variance.size != 2402 * 2402:
                raise ValueError(f"{key}: explicit weighted ratio errors missing")
            if not np.all(np.isfinite(raw_variance)) or np.any(raw_variance < 0):
                raise ValueError(f"{key}: nonfinite/negative explicit weighted ratio errors")
            # Read the raw fSumw2 rather than uproot.variances(), which can clip
            # invalid negative variances to zero. ROOT storage is y-outer.
            p = hist.values(flow=True)
            variance = raw_variance.reshape(2402, 2402).T
            d = stages[stage]
            for start in range(0, 2402, 64):
                block = slice(start, start + 64)
                ep, ev = normalized_moments(d["w"][block], d["w2"][block], d["row_w"][block], d["row_w2"][block])
                if not np.allclose(p[block], ep, rtol=2e-12, atol=0) or not np.allclose(variance[block], ev, rtol=2e-12, atol=0):
                    raise ValueError(f"{key}: normalized probability/weighted ratio error mismatch")
            if not np.allclose(p.sum(axis=1), (d["row_w"] > 0).astype(float), rtol=MOMENT_RTOL, atol=MOMENT_ATOL):
                raise ValueError(f"{stage}: normalized row sums do not include all Y flows")
            del hist, p, variance, raw_variance
        for stage in active_stages:
            for key in STAGE_ROW_STATUS_ALIASES[stage]:
                if key in root:
                    status = _hist(root, key, 1, x).values(flow=True)
                    expected = (stages[stage]["row_w"] > 0).astype(float)
                    # Without an explicit physical threshold only support is
                    # known. Never invent a negative physically-invalid label.
                    if not np.array_equal(status, expected):
                        raise ValueError(f"{key}: support RowStatus mismatch")
        return response


def _label_hist(hist: Any, labels: list[str] | tuple[str, ...] | None) -> Any:
    if labels:
        from uproot.writing.identify import to_THashList, to_TObjString
        objects = []
        for index, text in enumerate(labels, 1):
            obj = to_TObjString(text)
            obj._bases[0]._members["@fUniqueID"] = index
            objects.append(obj)
        hist.member("fXaxis")._members["fLabels"] = to_THashList(objects)
    return hist


def write_matrices(path: str | Path, response: CoincidenceMatrices) -> None:
    """Write native moments/ratio errors; read back before atomic no-clobber publish."""
    output = Path(path).absolute()
    _new_output(output)
    validate_matrices(response)
    active_stages = list(STAGES) + [s for s in OPTIONAL_STAGES if s in response.stages]
    fd, name = tempfile.mkstemp(prefix=f".{output.name}.", suffix=".partial", dir=output.parent)
    partial = Path(name)
    try:
        with os.fdopen(fd, "w+b") as stream:
            with uproot.recreate(stream) as root:
                x, y = response.x_edges, response.y_edges
                for stage in active_stages:
                    d = response.stages[stage]
                    entries = int(_total(d["row_count"]))
                    # Only one full dense cell plane is serialized at a time.
                    for k, key in (("count", f"RawProposal/{stage}"), ("w", f"Weighted_Response/SumW_{stage}"), ("w2", f"Weighted_Response/SumW2_{stage}")):
                        values = d[k].toarray()
                        errors = d["w2"].toarray() if k == "w" else np.zeros_like(values) if k == "w2" else values
                        root[key] = histogram_2d(values, x, y, f"{stage} {k}", errors, entries)
                        del values, errors
                    p, var = normalized_moments(d["w"], d["w2"], d["row_w"], d["row_w2"])
                    key = STAGE_NORMALIZED_KEYS[stage]
                    root[key] = histogram_2d(p, x, y, f"{stage}: conditional weighted probability", var, entries)
                    del p, var
                    for k, prefix in (("count", "Count"), ("w", "SumW"), ("w2", "SumW2")):
                        values = d[f"row_{k}"]
                        errors = d["row_w2"] if k == "w" else np.zeros_like(values) if k == "w2" else values
                        root[f"Denominators/{prefix}_{stage}"] = histogram_1d(values, x, f"{stage} row {k}", errors)
                    status = (d["row_w"] > 0).astype(float)
                    for alias in STAGE_ROW_STATUS_ALIASES[stage]:
                        root[alias] = histogram_1d(status, x, "0=zero target support; 1=positive target support", np.zeros_like(status))
                for k, suffix in (("count", "Counts"), ("w", "SumW"), ("w2", "SumW2")):
                    v = response.generated[k]
                    errors = response.generated["w2"] if k == "w" else np.zeros_like(v) if k == "w2" else v
                    root[f"Generated/{suffix}"] = histogram_1d(v, x, f"Generated {k}", errors)
                for name, d in response.diagnostics.items():
                    for k, suffix in (("count", "Count"), ("w", "SumW"), ("w2", "SumW2")):
                        v = d[k]
                        errors = d["w2"] if k == "w" else np.zeros_like(v) if k == "w2" else v
                        hist = histogram_1d(v, d["edges"], name, errors)
                        root[f"Diagnostic/{name}_{suffix}"] = _label_hist(hist, d.get("labels"))
                        if name == "Status" and k != "count":
                            alias = "W" if k == "w" else "W2"
                            root[f"Diagnostic/Status_{alias}"] = _label_hist(histogram_1d(v, d["edges"], name, errors), d.get("labels"))
                root["Metadata/manifest"] = json.dumps(response.manifest, sort_keys=True, allow_nan=False)
        actual = read_matrices(partial, response.manifest["generated_events"])
        if actual.manifest != response.manifest:
            raise ValueError("Written manifest differs")
        for stage in active_stages:
            for k in ("count", "w", "w2"):
                if (actual.stages[stage][k] != response.stages[stage][k]).nnz or not np.array_equal(actual.stages[stage][f"row_{k}"], response.stages[stage][f"row_{k}"]):
                    raise ValueError("Written stage moments differ")
        for k in ("count", "w", "w2"):
            if not np.array_equal(actual.generated[k], response.generated[k]):
                raise ValueError("Written generated moments differ")
        for name, d in response.diagnostics.items():
            for k in ("count", "w", "w2"):
                if not np.array_equal(actual.diagnostics[name][k], d[k]):
                    raise ValueError("Written diagnostic moments differ")
        del actual
        with partial.open("rb") as stream:
            os.fsync(stream.fileno())
        _publish_new(partial, output)
    finally:
        partial.unlink(missing_ok=True)
