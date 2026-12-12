"""Fail-closed thin-ROOT reader and same-event coincidence response statistics.

The pilot is truth assisted, uses deposited (not reconstructed) energy and has no
muon veto. Ratio errors are event-level self-normalized importance-sampling
influence estimates, conditional on a fixed source, without an n/(n-1) correction.
Missing/zero-weight denominators are reported as None, never as measured zero.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import uproot
from scipy import sparse

from weighted_response import CANONICAL_EDGES, effective_n, validate_moments

SCHEMA = "tao-coincidence-pilot-v1"
ENERGY_TOLERANCE_MEV = 0.001
CUTS = {
    "time_min_ns": 2000,
    "time_max_ns": 100000,
    "distance_max_mm": 500,
    "delayed_min_mev": 4,
    "delayed_max_mev": 10,
    "prompt_radius_max_mm": 800,
    "boundaries": "strict",
    "muon_veto": False,
}
STATUS_LABELS = {
    0: "single LS capture", 1: "no capture", 2: "outside LS capture",
    3: "multiple captures", 4: "unknown nuclear Q",
}
EVENT_FLOATS = tuple("""
Weight X Enu TkinN Radius VertexX VertexY VertexZ
PromptDepositLS PromptEMDepositLS PromptRecoilDepositLS
LateDepositLS DelayedDepositLS DelayedEMDepositLS DelayedRecoilDepositLS
CaptureTimeNS CaptureX CaptureY CaptureZ DeltaRMM
DelayedCentroidX DelayedCentroidY DelayedCentroidZ
ExpectedCaptureQMeV ObservedCaptureTransferMeV RetainedExcitationMeV
CaptureModelResidualMeV TransportResidualMeV PhysicalEnergyResidualMeV
AllDepositLS DepositOutside EscapeAvailable HorizonAvailable ClampRemovedMeV
MaxCaptureModelResidualMeV MaxStepTransportResidualMeV
""".split())
EVENT_INTS = ("EventID", "CaptureCount", "CaptureZTarget", "CaptureATarget", "Status")
EVENT_FLAGS = ("HasCapture", "InFV650", "InFV800", "PassTime", "PassDistance", "PassEnergy", "PassAll")
CAPTURE_FLOATS = tuple("""
TimeNS XMM YMM ZMM ExpectedQMeV ObservedTransferMeV RetainedExcitationMeV
ModelResidualMeV DepositLSMeV EMDepositLSMeV RecoilDepositLSMeV DepositOutsideMeV
""".split())
CAPTURE_INTS = ("EventID", "FamilyID", "TargetZ", "TargetA", "ResidualZ", "ResidualA")
CAPTURE_FLAGS = ("InLS", "IndependentQValid")
SIGNED_EVENT_FIELDS = {
    "VertexX", "VertexY", "VertexZ", "CaptureX", "CaptureY", "CaptureZ",
    "DelayedCentroidX", "DelayedCentroidY", "DelayedCentroidZ",
    "ObservedCaptureTransferMeV", "CaptureModelResidualMeV",
    "TransportResidualMeV", "PhysicalEnergyResidualMeV",
}
WINDOWS = ((0.7, 1.8), (1.8, 3.0), (3.0, 5.0), (5.0, 7.0), (7.0, 9.0))


@dataclass(frozen=True)
class CoincidencePilot:
    """Validated event arrays, manifest and explicit scientific gate failures."""

    events: dict[str, np.ndarray]
    captures: dict[str, np.ndarray]
    manifest: dict[str, Any]
    scientific_failures: tuple[str, ...]
    path: Path

    @property
    def scientific_valid(self) -> bool:
        """True only when metadata AND per-event physics checks passed."""
        return not self.scientific_failures

    def require_scientific(self) -> None:
        """Prevent a diagnostic reader from exporting an accepted kernel."""
        if not self.scientific_valid:
            raise ValueError("Scientific products forbidden: " + "; ".join(self.scientific_failures))


def _reject_constant(text: str) -> None:
    raise ValueError(f"Nonfinite JSON constant: {text}")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate manifest key: {key}")
        result[key] = value
    return result


def _tree_arrays(root: Any, name: str, floats: tuple[str, ...], ints: tuple[str, ...],
                 flags: tuple[str, ...]) -> dict[str, np.ndarray]:
    if name not in root:
        raise ValueError(f"Missing {name} tree")
    tree = root[name]
    names = floats + ints + flags
    missing = set(names) - set(tree.keys())
    if missing:
        raise ValueError(f"{name}: missing branches {sorted(missing)}")
    # Works with actual TTrees and synthetic uproot RNTuple fixtures.
    raw = tree.arrays(list(names), library="np")
    result = {key: np.asarray(raw[key]) for key in names}
    for key, values in result.items():
        if values.ndim != 1 or len(values) != tree.num_entries:
            raise ValueError(f"{name}/{key}: expected scalar branch")
        if values.dtype.kind not in "biuf" or not np.all(np.isfinite(values)):
            raise ValueError(f"{name}/{key}: nonfinite or nonnumeric branch")
        if key in ints and (values.dtype.kind not in "iu" or np.any(values < 0)):
            raise ValueError(f"{name}/{key}: expected nonnegative integer branch")
        if key in flags and (values.dtype.kind not in "biu" or np.any((values != 0) & (values != 1))):
            raise ValueError(f"{name}/{key}: expected boolean branch")
    return result


def strict_cut_flags(events: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Recompute C++ evaluate_coincidence, including outside-capture exclusion."""
    radius, time, distance, energy = (events[k] for k in ("Radius", "CaptureTimeNS", "DeltaRMM", "DelayedDepositLS"))
    has = (events["CaptureCount"] == 1) & (events["Status"] == 0)
    result = {
        "HasCapture": has,
        "InFV650": np.isfinite(radius) & (radius >= 0) & (radius < 650),
        "InFV800": np.isfinite(radius) & (radius >= 0) & (radius < 800),
        "PassTime": has & np.isfinite(time) & (time > 2000) & (time < 100000),
        "PassDistance": has & np.isfinite(distance) & (distance >= 0) & (distance < 500),
        "PassEnergy": has & np.isfinite(energy) & (energy > 4) & (energy < 10),
    }
    result["PassAll"] = result["InFV800"] & result["PassTime"] & result["PassDistance"] & result["PassEnergy"]
    return result


def _check_geometry_and_status(events: dict[str, np.ndarray], captures: dict[str, np.ndarray]) -> None:
    status, count = events["Status"], events["CaptureCount"]
    legal = ((status == 1) & (count == 0)) | ((status == 3) & (count > 1))
    legal |= np.isin(status, [0, 2, 4]) & (count == 1)
    if not np.all(legal):
        raise ValueError("Status/CaptureCount inconsistent")
    n = len(status)
    if not np.array_equal(np.sort(events["EventID"]), np.arange(n)):
        raise ValueError("Events must include every generated EventID exactly once, 0..N-1")
    radius = np.sqrt(sum(events[k] ** 2 for k in ("VertexX", "VertexY", "VertexZ")))
    if not np.allclose(radius, events["Radius"], rtol=1e-10, atol=1e-7):
        raise ValueError("Radius must be primary truth radius")
    single = count == 1
    distance = np.sqrt(sum((events[f"Capture{k}"] - events[f"Vertex{k}"]) ** 2 for k in "XYZ"))
    if not np.allclose(events["DeltaRMM"][single], distance[single], rtol=1e-10, atol=1e-7):
        raise ValueError("DeltaRMM must be capture truth minus primary, not delayed centroid")
    for key in ("CaptureTimeNS", "CaptureX", "CaptureY", "CaptureZ", "DeltaRMM", "CaptureZTarget", "CaptureATarget"):
        if np.any(events[key][~single] != 0):
            raise ValueError(f"{key}: absent single-capture truth must be zero")
    for key in ("DelayedDepositLS", "ExpectedCaptureQMeV", "ObservedCaptureTransferMeV", "RetainedExcitationMeV"):
        if np.any(events[key][count == 0] != 0):
            raise ValueError(f"{key}: no-capture sentinel must be zero")
    for key, expected in strict_cut_flags(events).items():
        if not np.array_equal(events[key], expected):
            raise ValueError(f"Stored {key} disagrees with strict truth-assisted cuts")
    ids = captures["EventID"]
    if np.any(ids >= n):
        raise ValueError("Captures contain unknown EventID")
    cap_counts = np.bincount(ids.astype(np.int64), minlength=n)
    by_id = np.argsort(events["EventID"])
    if not np.array_equal(cap_counts, count[by_id]):
        raise ValueError("Captures tree does not account for CaptureCount")
    if len(ids):
        pairs = np.column_stack((ids, captures["FamilyID"]))
        if np.any(captures["FamilyID"] == 0) or len(np.unique(pairs, axis=0)) != len(ids):
            raise ValueError("Capture family IDs must be positive and unique per event")
        event_index = by_id[ids.astype(np.int64)]
        cap_single = count[event_index] == 1
        expected_status = np.where(captures["IndependentQValid"], np.where(captures["InLS"], 0, 2), 4)
        if not np.array_equal(status[event_index][cap_single], expected_status[cap_single]):
            raise ValueError("Single-capture status disagrees with Captures truth")
        for event_key, capture_key in (("CaptureTimeNS", "TimeNS"), ("CaptureX", "XMM"),
                                       ("CaptureY", "YMM"), ("CaptureZ", "ZMM")):
            if not np.allclose(events[event_key][event_index][cap_single], captures[capture_key][cap_single], rtol=1e-10, atol=1e-7):
                raise ValueError(f"{event_key} disagrees with Captures tree")


def _physics_failures(manifest: dict[str, Any], events: dict[str, np.ndarray], captures: dict[str, np.ndarray]) -> tuple[str, ...]:
    diag = manifest["diagnostics"]
    failures = []
    if diag.get("scientific_valid") is not True:
        failures.append("diagnostics.scientific_valid is not true")
    for key in ("invalid_events", "transport_violations", "capture_model_violations"):
        if type(diag.get(key)) is not int or diag[key] != 0:
            failures.append(f"diagnostics.{key} is not integer zero")
    if diag.get("neutron_processes_verified") is not True:
        failures.append("neutron processes not verified")
    if np.any(events["Status"] == 4) or not np.all(captures["IndependentQValid"]):
        failures.append("unknown independent nuclear Q")
    for key in ("TransportResidualMeV", "PhysicalEnergyResidualMeV", "CaptureModelResidualMeV",
                "MaxStepTransportResidualMeV", "MaxCaptureModelResidualMeV"):
        if np.any(np.abs(events[key]) > ENERGY_TOLERANCE_MEV):
            failures.append(f"{key} exceeds 1 keV")
    if np.any(np.abs(captures["ModelResidualMeV"]) > ENERGY_TOLERANCE_MEV):
        failures.append("capture-family model residual exceeds 1 keV")
    q_residual = captures["ExpectedQMeV"] - captures["ObservedTransferMeV"]
    if not np.allclose(q_residual, captures["ModelResidualMeV"], rtol=1e-10, atol=1e-10):
        failures.append("independent Q/model transfer accounting inconsistent")
    known_q = captures["IndependentQValid"].astype(bool)
    if np.any((captures["ExpectedQMeV"][known_q] <= 0) | (captures["ExpectedQMeV"][known_q] >= 30)):
        failures.append("independent capture Q outside physical radiative-capture range")
    # Recompute the independent energy ledger; forged zero residual branches must
    # never override inconsistent deposits/transfers. Bad ledgers remain readable
    # in diagnostic mode so their causes can be plotted.
    sinks = sum(events[k] for k in ("AllDepositLS", "DepositOutside", "EscapeAvailable",
                                   "HorizonAvailable", "RetainedExcitationMeV"))
    incoming = events["X"] + events["TkinN"]
    for residual, transfer in (("TransportResidualMeV", "ObservedCaptureTransferMeV"),
                               ("PhysicalEnergyResidualMeV", "ExpectedCaptureQMeV")):
        expected = incoming + events[transfer] - sinks
        if not np.allclose(expected, events[residual], rtol=1e-10, atol=1e-9):
            failures.append(f"{residual} energy ledger inconsistent")
    n = len(events["EventID"])
    ids = captures["EventID"].astype(np.int64)
    order = np.argsort(events["EventID"])
    for event_field, capture_field in (
        ("ExpectedCaptureQMeV", "ExpectedQMeV"), ("ObservedCaptureTransferMeV", "ObservedTransferMeV"),
        ("RetainedExcitationMeV", "RetainedExcitationMeV"), ("CaptureModelResidualMeV", "ModelResidualMeV"),
        ("DelayedDepositLS", "DepositLSMeV"), ("DelayedEMDepositLS", "EMDepositLSMeV"),
        ("DelayedRecoilDepositLS", "RecoilDepositLSMeV"),
    ):
        totals = np.bincount(ids, weights=captures[capture_field], minlength=n)
        if not np.allclose(events[event_field][order], totals, rtol=1e-10, atol=1e-9):
            failures.append(f"{event_field} capture-family sum inconsistent")
    for key, observed in (("captures", len(ids)), ("missing_captures", int(np.sum(events["CaptureCount"] == 0))),
                          ("multiple_captures", int(np.sum(events["CaptureCount"] > 1)))):
        if key in diag and (type(diag[key]) is not int or diag[key] != observed):
            failures.append(f"diagnostics.{key} disagrees with event accounting")
    for key in ("max_abs_transport_residual_mev", "max_abs_capture_model_residual_mev",
                "max_abs_physical_residual_mev"):
        if key in diag and (type(diag[key]) not in (int, float) or not 0 <= diag[key] <= ENERGY_TOLERANCE_MEV):
            failures.append(f"diagnostics.{key} exceeds 1 keV or is invalid")
    return tuple(failures)


def read_pilot(path: str | Path, *, diagnostic: bool = False) -> CoincidencePilot:
    """Read the exact pilot schema. Diagnostic mode relaxes physics, not structure."""
    path = Path(path)
    with uproot.open(path) as root:
        if "Metadata/manifest" not in root or root["Metadata/manifest"].classname != "TObjString":
            raise ValueError("Expected Metadata/manifest TObjString JSON")
        manifest = json.loads(str(root["Metadata/manifest"]), parse_constant=_reject_constant,
                              object_pairs_hook=_unique_object)
        # Also rejects overflow-to-inf JSON numbers (e.g. 1e999).
        json.dumps(manifest, allow_nan=False)
        if not isinstance(manifest, dict) or manifest.get("schema") != SCHEMA:
            raise ValueError(f"Expected schema {SCHEMA}")
        for key in ("configuration", "cuts", "diagnostics"):
            if not isinstance(manifest.get(key), dict):
                raise ValueError(f"Missing manifest.{key}")
        for key, expected in CUTS.items():
            value = manifest["cuts"].get(key)
            wrong_type = type(value) is not bool if isinstance(expected, bool) else isinstance(value, bool)
            if value != expected or wrong_type:
                raise ValueError(f"Unexpected pilot cut {key}")
        config = manifest["configuration"]
        if config.get("ls_composition") not in ("gdls", "hc"):
            raise ValueError("Explicit gdls/hc composition required")
        for key in ("density_g_cm3", "prompt_window_ns", "transport_horizon_ns"):
            value = config.get(key)
            if type(value) not in (float, int) or value <= 0:
                raise ValueError(f"Invalid configuration.{key}")
        if not (config["prompt_window_ns"] < 2000 and 100000 < config["transport_horizon_ns"] <= 1000000):
            raise ValueError("Prompt gate/transport horizon inconsistent with pilot")
        generated = manifest.get("generated_events")
        if type(generated) is not int or not 0 <= generated <= 100000:
            raise ValueError("Invalid generated_events for small pilot")
        events = _tree_arrays(root, "Events", EVENT_FLOATS, EVENT_INTS, EVENT_FLAGS)
        captures = _tree_arrays(root, "Captures", CAPTURE_FLOATS, CAPTURE_INTS, CAPTURE_FLAGS)
    if len(events["EventID"]) != generated:
        raise ValueError("Events must include all generated events, including failed cuts")
    for key in EVENT_FLOATS:
        if key not in SIGNED_EVENT_FIELDS and np.any(events[key] < 0):
            raise ValueError(f"{key}: negative physical observable/weight")
    if not np.all(np.isfinite(events["Weight"] ** 2)):
        raise ValueError("Weight squared is nonfinite")
    _check_geometry_and_status(events, captures)
    failures = _physics_failures(manifest, events, captures)
    pilot = CoincidencePilot(events, captures, manifest, failures, path.resolve())
    if not diagnostic:
        pilot.require_scientific()
    return pilot


def weight_moments(weights: np.ndarray, mask: np.ndarray | None = None) -> dict[str, Any]:
    """Count/W/W2/effective N, retaining zero-weight proposal events."""
    values = np.asarray(weights, dtype=float)
    if mask is not None:
        values = values[np.asarray(mask, dtype=bool)]
    if values.ndim != 1 or np.any(values < 0) or not np.all(np.isfinite(values)):
        raise ValueError("Expected finite nonnegative scalar weights")
    n, w, w2 = len(values), float(values.sum()), float(np.dot(values, values))
    validate_moments(np.array([n]), np.array([w]), np.array([w2]))
    return {"count": n, "sumw": w, "sumw2": w2, "effective_n": float(effective_n(np.array(w), np.array(w2)))}


def paired_statistics(weights: np.ndarray, values: np.ndarray, pre: np.ndarray,
                      post: np.ndarray) -> dict[str, Any]:
    """Estimate pre/post conditional means and joint accepted yield with covariance.

    Joint post is sum(w*post*value)/sum(w*pre), not renormalized to selected
    events. Conditional post instead divides by Wpost. Difference uncertainties
    use paired influence vectors on the SAME generated events, not the sum of
    two independently simulated mean variances. The independent-error sum is
    retained only as a clearly labeled audit counterexample.
    """
    w, z = np.asarray(weights, float), np.asarray(values, float)
    before, after = np.asarray(pre, bool), np.asarray(post, bool)
    if w.ndim != 1 or any(a.shape != w.shape for a in (z, before, after)):
        raise ValueError("Paired arrays must be one-dimensional and equal length")
    weight_moments(w)
    if not np.all(np.isfinite(z)) or np.any(after & ~before):
        raise ValueError("Finite values and post subset of pre required")
    wb, wa = w * before, w * after
    den, selected = float(wb.sum()), float(wa.sum())
    if den == 0:
        return {"defined": False, "pre_mean": None, "joint_post_mean": None,
                "conditional_post_mean": None, "joint_difference": None,
                "joint_difference_variance": None, "joint_difference_error": None,
                "conditional_difference": None, "conditional_difference_variance": None,
                "conditional_difference_error": None, "efficiency": None, "efficiency_variance": None}
    mean_pre = float(np.dot(wb, z) / den)
    joint = float(np.dot(wa, z) / den)
    epsilon = selected / den
    psi_pre = wb * (z - mean_pre) / den
    psi_joint = wb * (after * z - joint) / den
    psi_eff = wb * (after - epsilon) / den
    covariance = float(np.dot(psi_pre, psi_joint))
    variance_pre, variance_joint = float(np.dot(psi_pre, psi_pre)), float(np.dot(psi_joint, psi_joint))
    difference_var = float(np.dot(psi_joint - psi_pre, psi_joint - psi_pre))
    result = {
        "defined": True, "pre_mean": mean_pre, "pre_variance": variance_pre,
        "joint_post_mean": joint, "joint_post_variance": variance_joint,
        "pre_joint_covariance": covariance, "joint_difference": joint - mean_pre,
        "joint_difference_variance": difference_var, "joint_difference_error": float(np.sqrt(difference_var)),
        "independent_variance_sum_NOT_used": variance_pre + variance_joint,
        "efficiency": epsilon, "efficiency_variance": float(np.dot(psi_eff, psi_eff)),
    }
    if selected > 0:
        conditional = float(np.dot(wa, z) / selected)
        psi_cond = wa * (z - conditional) / selected
        delta = psi_cond - psi_pre
        variance = float(np.dot(delta, delta))
        result.update(conditional_post_mean=conditional, conditional_post_variance=float(np.dot(psi_cond, psi_cond)),
                      pre_conditional_covariance=float(np.dot(psi_pre, psi_cond)),
                      conditional_difference=conditional - mean_pre,
                      conditional_difference_variance=variance, conditional_difference_error=float(np.sqrt(variance)))
    else:
        result.update(conditional_post_mean=None, conditional_post_variance=None,
                      pre_conditional_covariance=None, conditional_difference=None,
                      conditional_difference_variance=None, conditional_difference_error=None)
    return result


def pilot_diagnostics(pilot: CoincidencePilot) -> dict[str, Any]:
    """Cutflow and status tallies permitted even for scientifically invalid runs."""
    e = pilot.events
    weights = e["Weight"]
    masks = {"generated": np.ones(len(weights), bool), "pre_FV800": e["InFV800"].astype(bool)}
    current = masks["pre_FV800"].copy()
    for key in ("HasCapture", "PassTime", "PassDistance", "PassEnergy"):
        current &= e[key].astype(bool)
        masks[f"cumulative_{key}"] = current.copy()
    masks["selected_PassAll"] = e["PassAll"].astype(bool)
    pre, post = masks["pre_FV800"], masks["selected_PassAll"]
    efficiency = paired_statistics(weights, np.ones(len(weights)), pre, post)
    return {
        "cutflow": {key: weight_moments(weights, mask) for key, mask in masks.items()},
        "status": {str(code): {"label": label, **weight_moments(weights, e["Status"] == code)}
                   for code, label in STATUS_LABELS.items()},
        "weighted_selection_efficiency": efficiency["efficiency"],
        "weighted_selection_efficiency_variance": efficiency["efficiency_variance"],
        "efficiency_denominator": "all generated events with primary truth Radius < 800 mm",
        "diagnostic_only_if_invalid": not pilot.scientific_valid,
    }


def direct_windows(pilot: CoincidencePilot) -> dict[str, Any]:
    """Direct event-level deposited-energy windows, scientifically gated."""
    pilot.require_scientific()
    e = pilot.events
    pre, post = e["InFV800"], e["PassAll"]
    energy = e["PromptDepositLS"]
    window_values = {"total_including_flow": np.ones(len(energy)),
                     "regular_0_to_12": (energy >= 0) & (energy < 12),
                     "analysis_0.7_to_9": (energy >= 0.7) & (energy < 9)}
    window_values.update({f"{low:g}_to_{high:g}_MeV": (energy >= low) & (energy < high) for low, high in WINDOWS})
    result = {name: paired_statistics(e["Weight"], values, pre, post) for name, values in window_values.items()}
    result["mean_prompt_deposit_MeV"] = paired_statistics(e["Weight"], energy, pre, post)
    return result


def _sparse_moments(x: np.ndarray, y: np.ndarray, weights: np.ndarray, mask: np.ndarray) -> dict[str, Any]:
    shape = (len(CANONICAL_EDGES) + 1,) * 2
    ix, iy, w = x[mask], y[mask], weights[mask]
    cells = {}
    for name, data in (("count", np.ones(len(w), dtype=np.int64)), ("sumw", w), ("sumw2", w * w)):
        matrix = sparse.coo_matrix((data, (ix, iy)), shape=shape).tocsr()
        matrix.sum_duplicates()
        cells[name] = matrix
        cells[f"row_{name}"] = np.asarray(matrix.sum(axis=1)).ravel()
    validate_moments(cells["count"], cells["sumw"], cells["sumw2"], "coincidence sparse cells")
    return cells


def coincidence_response(pilot: CoincidencePilot) -> dict[str, Any]:
    """Canonical 5 keV sparse pre/post cells, row denominators and joint response.

    ROOT-style flow indices are 0 (underflow), 1..2400 (regular), 2401
    (overflow, including exactly 12 MeV). Post cells are NEVER divided by their
    own row denominator to manufacture an efficiency-one accepted kernel.
    Empty/zero-weight rows have zero numerical operators plus explicit masks.
    """
    pilot.require_scientific()
    e = pilot.events
    x = np.searchsorted(CANONICAL_EDGES, e["X"], side="right")
    y = np.searchsorted(CANONICAL_EDGES, e["PromptDepositLS"], side="right")
    pre = _sparse_moments(x, y, e["Weight"], e["InFV800"].astype(bool))
    post = _sparse_moments(x, y, e["Weight"], e["PassAll"].astype(bool))
    den = pre["row_sumw"]
    inv = np.divide(1.0, den, out=np.zeros_like(den), where=den > 0)
    epsilon = np.divide(post["row_sumw"], den, out=np.zeros_like(den), where=den > 0)
    joint = sparse.diags(inv) @ post["sumw"]
    pre_kernel = sparse.diags(inv) @ pre["sumw"]
    if not np.allclose(np.asarray(joint.sum(axis=1)).ravel(), epsilon, rtol=1e-12, atol=1e-12):
        raise ValueError("Joint response normalization mismatch")
    return {"edges_mev": CANONICAL_EDGES.copy(), "pre": pre, "post": post,
            "epsilon": epsilon, "row_defined": den > 0,
            "row_effective_n": effective_n(den, pre["row_sumw2"]),
            "pre_kernel": pre_kernel.tocsr(), "joint_response": joint.tocsr()}


def save_response(response: dict[str, Any], directory: Path) -> None:
    """Write sparse moment matrices and denominators to a new subdirectory."""
    directory.mkdir(exist_ok=False)
    arrays = {key: response[key] for key in ("edges_mev", "epsilon", "row_defined", "row_effective_n")}
    for stage in ("pre", "post"):
        for key, values in response[stage].items():
            if sparse.issparse(values):
                sparse.save_npz(directory / f"{stage}_{key}.npz", values)
            else:
                arrays[f"{stage}_{key}"] = values
    for key in ("pre_kernel", "joint_response"):
        sparse.save_npz(directory / f"{key}.npz", response[key])
    np.savez_compressed(directory / "denominators.npz", **arrays)
