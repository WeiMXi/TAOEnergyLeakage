"""Unit tests for the 20-keV benchmark grid loader and response-matrix folder."""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import types
import unittest

import numpy as np
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import fold_leakage_spectrum as folder


class FoldLeakageSpectrumTests(unittest.TestCase):
    def test_load_published_semantic_grid(self) -> None:
        grid = ROOT / "data" / "arxiv2405_18008_fig4_20keV_grid.csv"
        energy, benchmark, prompt = folder.load_grid(grid)
        self.assertGreater(len(energy), 400)
        self.assertTrue(np.allclose(np.diff(energy), 0.02, rtol=0, atol=1e-9))
        self.assertTrue(np.all(benchmark >= 0))
        self.assertTrue(np.all(prompt >= 0))

    def test_load_legacy_color_column_grid(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "legacy.csv"
            path.write_text(
                "E_MeV,Orange_ff7f0e,Green_2ca02c,Blue_1f77b4\n"
                "1.00,10.0,99.0,20.0\n"
                "1.02,15.0,88.0,25.0\n",
                encoding="utf-8",
            )
            energy, benchmark, prompt = folder.load_grid(path)
            np.testing.assert_allclose(energy, [1.00, 1.02])
            np.testing.assert_allclose(benchmark, [10.0, 15.0])
            np.testing.assert_allclose(prompt, [20.0, 25.0])

    def test_identity_kernel_preserves_spectrum(self) -> None:
        size = 2402
        eye = sparse.eye(size, format="csr", dtype=float)
        row_w = np.ones(size, dtype=float)
        matrices = types.SimpleNamespace(stages={"Selected": {"w": eye, "row_w": row_w}})
        energy = np.array([1.00, 1.02, 1.04])
        prompt = np.array([100.0, 200.0, 300.0])
        folded = folder.fold(matrices, energy, prompt, "Selected")
        np.testing.assert_allclose(folded, prompt, rtol=0, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
