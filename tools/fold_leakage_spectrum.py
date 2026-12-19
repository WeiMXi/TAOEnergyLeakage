#!/usr/bin/env python3
"""Fold the TAO energy-leakage response matrix into the 20-keV benchmark spectrum.

Reads a coincidence matrix ROOT file and the arXiv:2405.18008 Fig. 4 20-keV
benchmark grid, applies the published conditional response kernels for
FV650/FV800, and writes the folded leakage spectrum as CSV.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))


def load_grid(path: Path):
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise SystemExit(f"{path}: empty benchmark grid CSV")
    columns = set(rows[0])
    if {"E_MeV", "Benchmark_FV650_Leakage", "True_Prompt_Spectrum"} <= columns:
        benchmark_col, prompt_col = "Benchmark_FV650_Leakage", "True_Prompt_Spectrum"
    elif {"E_MeV", "Orange_ff7f0e", "Blue_1f77b4"} <= columns:
        benchmark_col, prompt_col = "Orange_ff7f0e", "Blue_1f77b4"
    else:
        raise SystemExit(
            f"{path}: expected columns ['Benchmark_FV650_Leakage', 'E_MeV', 'True_Prompt_Spectrum']"
        )
    energy = np.array([float(r["E_MeV"]) for r in rows])
    benchmark = np.array([float(r[benchmark_col]) for r in rows])
    prompt = np.array([float(r[prompt_col]) for r in rows])
    if np.any(np.diff(energy) <= 0):
        raise SystemExit(f"{path}: E_MeV must be strictly increasing")
    step = np.diff(energy)
    if not np.allclose(step, 0.02, rtol=0, atol=1e-9):
        raise SystemExit(f"{path}: expected a 20-keV grid")
    return energy, benchmark, prompt


def response_kernel(matrices, stage: str):
    selected = matrices.stages[stage]
    row_w = selected["row_w"][1:-1]
    return selected["w"][1:-1, 1:-1].tocsr().multiply(
        1.0 / np.where(row_w > 0, row_w, 1.0)[:, None]
    ).tocsr()


def fold(matrices, energy: np.ndarray, flux: np.ndarray, stage: str) -> np.ndarray:
    b_fine = np.zeros(2400)
    for k, e0 in enumerate(energy):
        i0 = int(round(e0 / 0.005))
        if i0 < 0 or i0 + 4 > b_fine.size:
            raise SystemExit(f"grid energy {e0} MeV is outside the 0-12 MeV matrix")
        b_fine[i0:i0 + 4] = flux[k] / 4.0
    y_fine = np.asarray(b_fine @ response_kernel(matrices, stage)).ravel()
    folded = np.zeros_like(energy)
    for k, e0 in enumerate(energy):
        i0 = int(round(e0 / 0.005))
        folded[k] = y_fine[i0:i0 + 4].sum()
    return folded


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--matrices", type=Path,
                        default=ROOT / "runs/run_100m/final/coincidence.root")
    parser.add_argument("--grid-csv", type=Path,
                        default=ROOT / "data/arxiv2405_18008_fig4_20keV_grid.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/leakage_spectrum.csv")
    parser.add_argument("--expected-events", type=int, default=None,
                        help="optional exact generated-event count to validate")
    args = parser.parse_args()

    if args.output.exists():
        raise SystemExit(f"refusing to overwrite existing output: {args.output}")
    from coincidence_matrix_io import read_matrices

    energy, benchmark, prompt = load_grid(args.grid_csv)
    matrices = read_matrices(args.matrices, expected_events=args.expected_events)
    fv650 = fold(matrices, energy, prompt, "Selected_FV650")
    fv800 = fold(matrices, energy, prompt, "Selected")

    for e0 in (1.10, 8.0):
        if not np.any(np.isclose(energy, e0)):
            raise SystemExit(f"grid does not contain required comparison point {e0} MeV")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow([
            "E_MeV", "True_Prompt_Spectrum", "Benchmark_FV650_Leakage",
            "Folded_ThisWork_FV650", "Folded_ThisWork_FV800",
            "RelDiff_FV650_vs_Benchmark_percent", "RelDiff_FV800_vs_Benchmark_percent",
        ])
        for k, e0 in enumerate(energy):
            rel650 = (fv650[k] - benchmark[k]) / benchmark[k] * 100.0 if benchmark[k] > 0 else None
            rel800 = (fv800[k] - benchmark[k]) / benchmark[k] * 100.0 if benchmark[k] > 0 else None
            writer.writerow([
                f"{e0:.6f}", f"{prompt[k]:.6f}", f"{benchmark[k]:.6f}",
                f"{fv650[k]:.6f}", f"{fv800[k]:.6f}",
                "" if rel650 is None else f"{rel650:.6f}",
                "" if rel800 is None else f"{rel800:.6f}",
            ])
    print(f"generated_events={matrices.manifest['generated_events']}")
    print(f"FV650 integral={fv650.sum():.6f}  FV800 integral={fv800.sum():.6f}")
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())