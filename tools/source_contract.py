"""Source-table validation entry point for production admission."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import uproot

from weighted_response import CANONICAL_EDGES, canonical_axes


def _probability(values: Any, name: str) -> np.ndarray:
    result = np.asarray(values, dtype=float)
    if (not np.all(np.isfinite(result)) or np.any(result < 0)
            or not np.isclose(result.sum(), 1.0, rtol=0, atol=2e-9)):
        raise ValueError(f"{name}: finite nonnegative probabilities summing to one required")
    return result



def read_source_manifest(path: str | Path) -> dict[str, Any]:
    """Return metadata only after numerical CDF/target contracts are validated."""
    with uproot.open(path) as root:
        obj = root["Metadata/manifest"]
        if obj.classname != "TObjString":
            raise ValueError("Source Metadata/manifest must be TObjString")
        manifest = json.loads(str(obj))
        for key in ("EnuProbability", "AngleEnergyNodes", "AngleCosineNodes",
                    "TargetPrompt", "TargetIntrinsic"):
            if root[key].classname != "TH1D":
                raise ValueError(f"{key}: expected TH1D")
        for key in ("AngleCDF", "TargetJoint"):
            if root[key].classname != "TH2D":
                raise ValueError(f"{key}: expected TH2D")
        for key in ("TargetPrompt", "TargetIntrinsic"):
            canonical_axes(root[key].axis().edges(), key)
        for axis in root["TargetJoint"].axes:
            canonical_axes(axis.edges(), "TargetJoint")

        hist = root["EnuProbability"]
        if np.any(hist.values(flow=True)[[0, -1]] != 0):
            raise ValueError("EnuProbability cannot have unmodeled flow mass")
        edges = hist.axis().edges()
        if (edges.ndim != 1 or len(edges) < 2 or not np.all(np.isfinite(edges))
                or np.any(np.diff(edges) <= 0)):
            raise ValueError("Invalid EnuProbability edges")
        _probability(hist.values(flow=False), "EnuProbability")

        masses: dict[str, float] = {}
        for name in ("electron", "proton", "neutron"):
            parameter = root[f"Masses/{name}"]
            if parameter.classname not in ("TParameter<double>", "TParameter<Double_t>"):
                raise ValueError(f"Masses/{name}: expected TParameter<double>")
            masses[name] = float(parameter.member("fVal"))
        if set(masses) != {"electron", "proton", "neutron"} or any(
                not np.isfinite(v) or v <= 0 for v in masses.values()):
            raise ValueError("Invalid particle masses")
        if masses["neutron"] <= masses["proton"] + masses["electron"]:
            raise ValueError("Unphysical IBD masses")
        recorded = manifest.get("mass_mev", {})
        for name, value in masses.items():
            if not np.isclose(recorded.get(name, np.nan), value, rtol=0, atol=2e-10):
                raise ValueError("Manifest/TParameter masses disagree")

        energy = root["AngleEnergyNodes"].values(flow=False)
        cosine = root["AngleCosineNodes"].values(flow=False)
        cdf = root["AngleCDF"].values(flow=False)
        for nodes, name in ((energy, "AngleEnergyNodes"), (cosine, "AngleCosineNodes")):
            if (nodes.ndim != 1 or len(nodes) < 2 or not np.all(np.isfinite(nodes))
                    or np.any(np.diff(nodes) <= 0)):
                raise ValueError(f"{name}: finite increasing nodes required")
        if (not np.allclose(energy[[0, -1]], edges[[0, -1]], rtol=0, atol=2e-12)
                or not np.array_equal(cosine[[0, -1]], [-1, 1])):
            raise ValueError("Angular nodes must include source endpoints and cos=-1,+1")
        if (cdf.shape != (len(energy), len(cosine)) or not np.all(np.isfinite(cdf))
                or np.any(cdf < 0) or np.any(cdf > 1) or np.any(np.diff(cdf, axis=1) < 0)):
            raise ValueError("Invalid indexed angle CDF")
        if not np.array_equal(cdf[:, 0], np.zeros(len(energy))) or not np.array_equal(
                cdf[:, -1], np.ones(len(energy))):
            raise ValueError("AngleCDF row endpoints must be exactly 0 and 1")

        prompt = root["TargetPrompt"].values(flow=True)
        intrinsic = root["TargetIntrinsic"].values(flow=True)
        joint = root["TargetJoint"].values(flow=True)
        size = len(CANONICAL_EDGES) + 1
        if prompt.shape != (size,) or intrinsic.shape != (size,) or joint.shape != (size, size):
            raise ValueError("Target shapes must be canonical and flow-inclusive")
        for values, name in ((prompt, "TargetPrompt"), (intrinsic, "TargetIntrinsic"),
                             (joint, "TargetJoint")):
            _probability(values, name)
        if (not np.allclose(joint.sum(axis=1), prompt, rtol=2e-9, atol=2e-12)
                or not np.allclose(joint.sum(axis=0), intrinsic, rtol=2e-9, atol=2e-12)):
            raise ValueError("TargetJoint row/column sums must match prompt/intrinsic")

    if type(manifest.get("source_schema_version")) is not int or manifest["source_schema_version"] != 2:
        raise ValueError("Expected source_schema_version 2")
    if (manifest.get("angle_frame") != "lab_neutrino_positron_cosine"
            or manifest.get("energy_density") != "piecewise_constant_interval_mass_over_width"):
        raise ValueError("Unsupported angular frame or source probability measure")
    if (manifest.get("isotopes") != ["U235", "U238", "Pu239", "Pu241"]
            or manifest.get("fission_weights") != [0.58, 0.07, 0.30, 0.05]):
        raise ValueError("Unexpected isotope order or fission fractions")
    json.dumps(manifest, allow_nan=False)
    if edges[-1] > 15.0 + 1e-9:
        raise ValueError("Production source exceeds the declared 15 MeV support")
    return manifest