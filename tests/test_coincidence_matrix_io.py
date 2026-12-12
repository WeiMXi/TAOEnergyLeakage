"""Synthetic-only canonical sparse tests; no transport, installation or 100M mock."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
import uproot
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import coincidence_matrix_io as io
import merge_coincidence_matrices as merge
from coincidence_response import CUTS
from response_io import histogram_2d


def fixture(seed: int = 17, job: str = "synthetic-only") -> io.CoincidenceMatrices:
    """Four events, unequal weights, zero-weight proposal and both X/Y flows."""
    x, y, weights = np.array([100, 100, 2401, 0]), np.array([0, 2401, 250, 300]), np.array([1., 2., 3., 0.])
    stages = {}
    for stage, mask in (("Pre", np.ones(4, bool)), ("Selected", np.array([True, False, True, False]))):
        d = {}
        for k, values in (("count", np.ones(4, dtype=np.uint64)), ("w", weights), ("w2", weights**2)):
            matrix = sparse.coo_matrix((values[mask], (x[mask], y[mask])), shape=(2402, 2402)).tocsr()
            matrix.eliminate_zeros()
            d[k] = matrix
            d[f"row_{k}"] = np.asarray(matrix.sum(axis=1)).ravel()
        stages[stage] = d
    generated = {k: stages["Pre"][f"row_{k}"].copy() for k in ("count", "w", "w2")}
    diagnostics = {}
    for name, count, w, w2 in (
        ("Cutflow", [4,4,2,2,2,2,2], [6,6,4,4,4,4,4], [14,14,10,10,10,10,10]),
        ("Status", [2,2,0,0,0], [4,2,0,0,0], [10,4,0,0,0]),
    ):
        diagnostics[name] = {
            "count": np.r_[0, count, 0].astype(np.uint64),
            "w": np.r_[0, w, 0].astype(float), "w2": np.r_[0, w2, 0].astype(float),
            "edges": np.arange(len(count)+1, dtype=float),
            "labels": list(io.CUTFLOW_LABELS) if name == "Cutflow" else None,
        }
    manifest = {
        "schema": io.SCHEMA, "generated_events": 4, "seed": seed, "job_id": job,
        "source_manifest": {"synthetic_only": True}, "cuts": dict(CUTS),
        "configuration": {"production_matrices": True, "ls_composition": "gdls", "density_g_cm3": .916,
            "material_temperature_kelvin": 173, "gd_mass_fraction": .001,
            "ls_element_mass_fractions": {"C": .87912, "H": .11988, "Gd": .001},
            "neutrino_source": "cylinder", "core_center_mm": [-43200,0,0], "core_radius_mm": 1850,
            "core_height_mm": 4200, "ls_radius_mm": 900, "source_radius_mm": 800, "world_radius_mm": 1200,
            "proposal_flat_fraction": .5, "prompt_window_ns": 200, "transport_horizon_ns": 200000},
        "diagnostics": {"scientific_valid": True, "neutron_processes_verified": True,
            "invalid_events": 0, "transport_violations": 0, "capture_model_violations": 0,
            "max_abs_transport_residual_mev": .00001, "max_abs_capture_model_residual_mev": .00002,
            "max_abs_physical_residual_mev": .00003, "missing_captures": 2, "multiple_captures": 0,
            "captures": 2, "clamped_steps": 0, "clamp_removed_mev": 0.,
            "spatial_attempts": 5, "spatial_rejections": 1},
    }
    return io.CoincidenceMatrices(manifest, stages, generated, diagnostics, io.CANONICAL_EDGES.copy(), io.CANONICAL_EDGES.copy())


class InMemoryTests(unittest.TestCase):
    def test_canonical_flows_and_sparse_moments(self):
        response = fixture()
        io.validate_matrices(response, 4)
        self.assertTrue(sparse.isspmatrix_csr(response.stages["Pre"]["w"]))
        self.assertEqual(response.generated["count"][[0,100,2401]].tolist(), [1,2,1])

    def test_schema_failed_science_and_strict_maxima(self):
        for field, value in (("schema", "tao-coincidence-pilot-v1"), ("generated_events", 5)):
            r = fixture(); r.manifest[field] = value
            with self.assertRaises(ValueError): io.validate_matrices(r)
        for field, value in (("invalid_events", 1), ("scientific_valid", False),
                             ("neutron_processes_verified", False), (io.MAXIMA[0], .001)):
            r = fixture(); r.manifest["diagnostics"][field] = value
            with self.assertRaises(ValueError): io.validate_matrices(r)
        r = fixture(); r.manifest["cuts"]["muon_veto"] = 0
        with self.assertRaisesRegex(ValueError, "strict cut"): io.validate_matrices(r)
        r = fixture(); r.manifest["generated_events"] = 1_000_001
        with self.assertRaisesRegex(ValueError, "1M"): io.validate_matrices(r)

    def test_cauchy_row_identities_and_selected_nesting(self):
        r = fixture(); r.stages["Pre"]["w"].data[0] = 100
        with self.assertRaisesRegex(ValueError, "Cauchy|support"): io.validate_matrices(r)
        r = fixture(); r.stages["Pre"]["row_count"][100] += 1
        with self.assertRaises(ValueError): io.validate_matrices(r)
        r = fixture(); r.stages["Selected"]["w"] = r.stages["Pre"]["w"].copy()
        with self.assertRaises(ValueError): io.validate_matrices(r)
        r = fixture(); r.diagnostics["Cutflow"]["count"][5] = 3
        with self.assertRaises(ValueError): io.validate_matrices(r)
        r = fixture(); r.diagnostics["Status"]["count"][5] = 1
        with self.assertRaisesRegex(ValueError, "unknown nuclear Q"): io.validate_matrices(r)

    def test_merge_exact_total_independence_config_and_maxima(self):
        a, b = fixture(), fixture(18, "synthetic-only-b")
        b.manifest["diagnostics"][io.MAXIMA[0]] = .0005
        result = merge.merge_responses(iter([a,b]), expected_events=8)
        self.assertEqual(result.manifest["generated_events"], 8)
        self.assertEqual(result.manifest["diagnostics"][io.MAXIMA[0]], .0005)
        self.assertEqual(result.manifest["diagnostics"]["spatial_attempts"], 10)
        self.assertEqual(a.manifest["generated_events"], 4)
        self.assertEqual(result.stages["Selected"]["row_w"][100], 2.)
        for responses in ([a,a], [a,fixture(17,"different-job")], [a,fixture(19,a.manifest["job_id"])]):
            with self.assertRaisesRegex(ValueError, "Duplicate"): merge.merge_responses(iter(responses))
        b.manifest["source_manifest"]["different"] = True
        with self.assertRaisesRegex(ValueError, "mismatch"): merge.merge_responses(iter([a,b]))
        with self.assertRaisesRegex(ValueError, "Expected"): merge.merge_responses(iter([a]), expected_events=8)


class RootTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.directory = Path(cls.temp.name)
        cls.base = cls.directory / "synthetic.root"
        io.write_matrices(cls.base, fixture())

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def copy_root(self, name):
        path = self.directory / name
        shutil.copyfile(self.base, path)
        return path

    def test_roundtrip_native_normalized_selected_flows(self):
        result = io.read_matrices(self.base, 4)
        self.assertEqual(result.stages["Selected"]["w"][2401,250], 3)
        with uproot.open(self.base, object_cache=None, array_cache=None) as root:
            h = root["Normalized/Energy_leakage_FV800"]
            self.assertEqual(h.classname, "TH2D")
            values = h.values(flow=True)
            self.assertEqual(values[100,0], 1)
            self.assertEqual(values[2401,250], 1)
            self.assertEqual(root["Preselection/Energy_leakage_FV800"].values(flow=True)[100,2401], 2/3)
        with self.assertRaises(FileExistsError): io.write_matrices(self.base, fixture())

    def test_no_trees_duplicate_json_and_axes(self):
        path = self.copy_root("tree.root")
        with uproot.update(path) as root: root.mktree("Events", {"EventID": "uint64"})
        with self.assertRaisesRegex(ValueError, "trees"): io.read_matrices(path)
        path = self.copy_root("duplicate.root")
        text = json.dumps(fixture().manifest).replace('"seed": 17', '"seed": 17, "seed": 18')
        with uproot.update(path) as root: root["Metadata/manifest"] = text
        with self.assertRaisesRegex(ValueError, "Duplicate"): io.read_matrices(path)
        path = self.copy_root("axes.root")
        with uproot.update(path) as root:
            root["RawProposal/Pre"] = histogram_2d(np.zeros((4,4)), np.array([0.,6.,12.]), np.array([0.,6.,12.]), "bad axes")
        with self.assertRaisesRegex(ValueError, "canonical"): io.read_matrices(path)

    def test_bad_normalization_errors_and_exact_n(self):
        path = self.copy_root("normalization.root")
        p = np.zeros((2402,2402)); p[100,0] = .5; p[2401,250] = 1
        with uproot.update(path) as root:
            root["Normalized/Energy_leakage_FV800"] = histogram_2d(p, io.CANONICAL_EDGES, io.CANONICAL_EDGES, "wrong denominator", np.zeros_like(p))
        with self.assertRaisesRegex(ValueError, "normalized probability"): io.read_matrices(path)
        path = self.copy_root("errors.root")
        p[100,0] = 1
        with uproot.update(path) as root:
            root["Normalized/Energy_leakage_FV800"] = histogram_2d(p, io.CANONICAL_EDGES, io.CANONICAL_EDGES, "wrong errors", p)
        with self.assertRaisesRegex(ValueError, "ratio error"): io.read_matrices(path)
        with self.assertRaisesRegex(ValueError, "Expected"): io.read_matrices(self.base, 5)

    def test_stream_file_merge_and_readback(self):
        source = self.copy_root("independent.root")
        manifest = fixture(18, "synthetic-independent").manifest
        with uproot.update(source) as root:
            root["Metadata/manifest"] = json.dumps(manifest)
        output = self.directory / "merged-eight-synthetic-events.root"
        result = merge.merge_files(iter([self.base, source]), output, expected_events=8)
        self.assertEqual(result.manifest["generated_events"], 8)
        actual = io.read_matrices(output, 8)
        self.assertEqual(len(actual.manifest["runs"]), 2)
        self.assertEqual(actual.manifest["merge"]["inputs"][0]["sha256"], merge.sha256(self.base))
        self.assertEqual(actual.generated["count"].sum(), 8)

    def test_hash_receipt_audit(self):
        receipt = {"acceptance_schema_version": 1, "job_id": "synthetic-only", "seed": 17,
                   "generated_events": 4,
                   "files": {"output": {"path": str(self.base), "sha256": merge.sha256(self.base)}},
                   "validation": {"generated_events": 4, "invalid_events": 0, "transport_violations": 0,
                                  "capture_model_violations": 0}}
        path = self.directory / "acceptance.json"
        path.write_text(json.dumps(receipt))
        record = merge._receipt(path, self.base, merge.sha256(self.base), fixture())
        self.assertEqual(record["sha256"], merge.sha256(path))
        receipt["generated_events"] = 1_000_000
        path.write_text(json.dumps(receipt))
        with self.assertRaisesRegex(ValueError, "generated_events differs"):
            merge._receipt(path, self.base, merge.sha256(self.base), fixture())
        receipt["generated_events"] = 4
        receipt["files"]["output"]["sha256"] = "0"*64
        path.write_text(json.dumps(receipt))
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            merge._receipt(path, self.base, merge.sha256(self.base), fixture())


if __name__ == "__main__":
    unittest.main()
