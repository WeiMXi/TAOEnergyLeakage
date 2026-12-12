"""Synthetic-only strict-cut and paired-statistics tests; no transport or production."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
import unittest

import numpy as np

TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS))
import coincidence_response as coincidence


def manifest(n: int) -> dict:
    return {
        "schema": coincidence.SCHEMA, "generated_events": n,
        "seed": 71, "job_id": "synthetic-only", "official_selection_stage": "unknown",
        "source_manifest": {"synthetic": True},
        "configuration": {"ls_composition": "gdls", "density_g_cm3": 0.916,
                          "gd_mass_fraction": 0.001, "prompt_window_ns": 200,
                          "transport_horizon_ns": 200000},
        "cuts": dict(coincidence.CUTS),
        "diagnostics": {"scientific_valid": True, "invalid_events": 0,
                        "transport_violations": 0, "capture_model_violations": 0,
                        "neutron_processes_verified": True},
    }


def fixture(n: int = 4, statuses: list[int] | None = None) -> tuple[dict, dict, dict]:
    """All events are retained; status 2 keeps nonzero physical capture truth."""
    e = {key: np.zeros(n, dtype=np.float64) for key in coincidence.EVENT_FLOATS}
    e.update({key: np.zeros(n, dtype=np.int32) for key in coincidence.EVENT_INTS})
    e["EventID"] = np.arange(n, dtype=np.uint64)
    e.update({key: np.zeros(n, dtype=np.bool_) for key in coincidence.EVENT_FLAGS})
    e["Weight"][:] = np.arange(1, n + 1)
    e["X"][:] = 3
    e["Enu"][:] = 4
    e["PromptDepositLS"][:] = 3
    e["PromptEMDepositLS"][:] = 3
    e["Radius"][:] = 100
    e["VertexX"][:] = 100
    statuses = statuses if statuses is not None else [0] * n
    records = []
    for i, status in enumerate(statuses):
        e["Status"][i] = status
        count = 0 if status == 1 else 2 if status == 3 else 1
        e["CaptureCount"][i] = count
        for family in range(1, count + 1):
            r = {key: 0.0 for key in coincidence.CAPTURE_FLOATS}
            r.update({key: 0 for key in coincidence.CAPTURE_INTS})
            r.update({key: False for key in coincidence.CAPTURE_FLAGS})
            r.update(EventID=i, FamilyID=family, TargetZ=64, TargetA=157,
                     ResidualZ=64, ResidualA=158, TimeNS=10000, XMM=200,
                     ExpectedQMeV=8, ObservedTransferMeV=8, InLS=status != 2,
                     IndependentQValid=status != 4, DepositLSMeV=0 if status == 2 else 8,
                     EMDepositLSMeV=0 if status == 2 else 8,
                     DepositOutsideMeV=8 if status == 2 else 0)
            records.append(r)
        if count == 1:
            e["CaptureTimeNS"][i] = 10000
            e["CaptureX"][i] = 200
            e["DeltaRMM"][i] = 100
            e["CaptureZTarget"][i] = 64
            e["CaptureATarget"][i] = 157
        e["ExpectedCaptureQMeV"][i] = e["ObservedCaptureTransferMeV"][i] = 8 * count
        e["DelayedDepositLS"][i] = e["DelayedEMDepositLS"][i] = 0 if status == 2 else 8 * count
        e["AllDepositLS"][i] = 3 + e["DelayedDepositLS"][i]
        e["DepositOutside"][i] = 8 if status == 2 else 0
    e.update(coincidence.strict_cut_flags(e))
    c = {key: np.array([r[key] for r in records], dtype=np.float64) for key in coincidence.CAPTURE_FLOATS}
    c.update({key: np.array([r[key] for r in records], dtype=np.int32) for key in coincidence.CAPTURE_INTS})
    c["EventID"] = np.array([r["EventID"] for r in records], dtype=np.uint64)
    c.update({key: np.array([r[key] for r in records], dtype=np.bool_) for key in coincidence.CAPTURE_FLAGS})
    m = manifest(n)
    if 4 in statuses:
        m["diagnostics"].update(scientific_valid=False, invalid_events=1, capture_model_violations=1)
    return m, e, c


class StrictCutTests(unittest.TestCase):
    def test_exact_boundaries_are_excluded(self) -> None:
        _, base, _ = fixture(1)
        for field, value, flag in (
            ("CaptureTimeNS", 2000, "PassTime"), ("CaptureTimeNS", 100000, "PassTime"),
            ("DeltaRMM", 500, "PassDistance"), ("Radius", 800, "InFV800"),
            ("DelayedDepositLS", 4, "PassEnergy"), ("DelayedDepositLS", 10, "PassEnergy"),
        ):
            with self.subTest(field=field, value=value):
                e = copy.deepcopy(base)
                e[field][0] = value
                cuts = coincidence.strict_cut_flags(e)
                self.assertFalse(cuts[flag][0])
                self.assertFalse(cuts["PassAll"][0])

    def test_just_inside_boundaries_pass(self) -> None:
        _, e, _ = fixture(1)
        e["Radius"][0] = np.nextafter(800.0, 0)
        e["DeltaRMM"][0] = np.nextafter(500.0, 0)
        for time in (np.nextafter(2000.0, np.inf), np.nextafter(100000.0, 0)):
            for energy in (np.nextafter(4.0, np.inf), np.nextafter(10.0, 0)):
                e["CaptureTimeNS"][0], e["DelayedDepositLS"][0] = time, energy
                self.assertTrue(coincidence.strict_cut_flags(e)["PassAll"][0])
        e["DeltaRMM"][0] = 0
        self.assertTrue(coincidence.strict_cut_flags(e)["PassDistance"][0])

    def test_outside_capture_and_multiple_fail_all_capture_cuts(self) -> None:
        _, e, _ = fixture(3, [0, 2, 3])
        cuts = coincidence.strict_cut_flags(e)
        for flag in ("HasCapture", "PassTime", "PassDistance", "PassEnergy", "PassAll"):
            np.testing.assert_array_equal(cuts[flag], [True, False, False])


class PairedStatisticsTests(unittest.TestCase):
    def test_unequal_weight_ratio_and_paired_influence(self) -> None:
        w = np.array([1.0, 2.0, 4.0, 3.0])
        z = np.array([2.0, 5.0, 1.0, 7.0])
        pre = np.array([1, 1, 1, 0], bool)
        post = np.array([1, 0, 1, 0], bool)
        result = coincidence.paired_statistics(w, z, pre, post)
        mean = 16 / 7
        joint = 6 / 7
        wb = w * pre
        before = wb * (z - mean) / 7
        after = wb * (post * z - joint) / 7
        conditional = w * post * (z - 6 / 5) / 5
        self.assertAlmostEqual(result["pre_mean"], mean)
        self.assertAlmostEqual(result["joint_post_mean"], joint)
        self.assertAlmostEqual(result["conditional_post_mean"], 6 / 5)
        self.assertAlmostEqual(result["pre_joint_covariance"], np.dot(before, after))
        self.assertAlmostEqual(result["joint_difference_variance"], np.dot(after - before, after - before))
        self.assertAlmostEqual(result["conditional_difference_variance"], np.dot(conditional - before, conditional - before))
        self.assertNotAlmostEqual(result["joint_difference_variance"], result["independent_variance_sum_NOT_used"])

    def test_all_pass_paired_difference_variance_is_zero(self) -> None:
        result = coincidence.paired_statistics(np.array([1., 5., 2.]), np.array([2., 8., 4.]),
                                               np.ones(3, bool), np.ones(3, bool))
        self.assertGreater(result["pre_variance"], 0)
        self.assertGreater(result["independent_variance_sum_NOT_used"], 0)
        self.assertEqual(result["joint_difference_variance"], 0)
        self.assertEqual(result["conditional_difference_variance"], 0)
        self.assertEqual(result["efficiency_variance"], 0)

    def test_efficiency_uncertainty_uses_squared_unequal_weights(self) -> None:
        w = np.array([1., 3., 2.])
        post = np.array([1, 0, 1], bool)
        result = coincidence.paired_statistics(w, np.ones(3), np.ones(3, bool), post)
        self.assertEqual(result["efficiency"], 0.5)
        expected = np.sum((w * (post - 0.5) / 6) ** 2)
        self.assertAlmostEqual(result["efficiency_variance"], expected)
        self.assertAlmostEqual(result["joint_difference_variance"], expected)

    def test_weight_scale_invariance(self) -> None:
        args = (np.array([1., 4., 2.]), np.array([2., 5., 8.]), np.ones(3, bool), np.array([1, 0, 1], bool))
        a = coincidence.paired_statistics(*args)
        b = coincidence.paired_statistics(args[0] * 100, *args[1:])
        for key in a:
            if isinstance(a[key], float):
                self.assertAlmostEqual(a[key], b[key])

    def test_empty_zero_weight_and_no_selected(self) -> None:
        for w in (np.array([]), np.zeros(3)):
            result = coincidence.paired_statistics(w, np.ones(len(w)), np.ones(len(w), bool), np.ones(len(w), bool))
            self.assertFalse(result["defined"])
            self.assertIsNone(result["efficiency"])
            json.dumps(result, allow_nan=False)
        result = coincidence.paired_statistics(np.ones(3), np.arange(3), np.ones(3, bool), np.zeros(3, bool))
        self.assertEqual(result["joint_post_mean"], 0)
        self.assertIsNone(result["conditional_post_mean"])
        self.assertEqual(result["efficiency"], 0)

    def test_post_must_be_subset(self) -> None:
        with self.assertRaisesRegex(ValueError, "subset"):
            coincidence.paired_statistics(np.ones(2), np.ones(2), np.array([0, 1], bool), np.ones(2, bool))




if __name__ == "__main__":
    unittest.main()
