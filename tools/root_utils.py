"""Shared ROOT histogram, moment-validation, and atomic-publication utilities."""
from __future__ import annotations

import ctypes
import errno
import os
from pathlib import Path
from typing import Any

import numpy as np
from scipy import sparse
from uproot.writing.identify import to_TAxis, to_TH1x, to_TH2x

EXACT_LIMIT = 2**53
X_TITLE = "T_e+ + 2 m_e (MeV)"
Y_TITLE = "Edep (MeV)"
CANONICAL_EDGES = np.linspace(0.0, 12.0, 2401)
MOMENT_RTOL = 2e-10
MOMENT_ATOL = 2e-12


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
    regular = values[1:-1, 1:-1]
    xc, yc = (x[:-1] + x[1:]) / 2, (y[:-1] + y[1:]) / 2
    rx, ry = regular.sum(axis=1), regular.sum(axis=0)
    return to_TH2x(None, title, data, float(data.sum() if entries is None else entries), float(regular.sum()),
                   float(var.sum()), float(rx @ xc), float(rx @ xc**2), float(ry @ yc), float(ry @ yc**2),
                   float(xc @ regular @ yc), var, _axis(x, X_TITLE, "xaxis"), _axis(y, Y_TITLE, "yaxis"))


def effective_n(sumw: np.ndarray, sumw2: np.ndarray) -> np.ndarray:
    """Calculate effective counts W^2/W2 without filling empty target rows."""
    return np.divide(np.square(sumw), sumw2, out=np.zeros_like(sumw, dtype=float), where=sumw2 > 0)


def canonical_axes(edges: np.ndarray, name: str) -> None:
    """Require exactly the canonical 2400 bins, 0..12 MeV at 5 keV."""
    if np.shape(edges) != CANONICAL_EDGES.shape or not np.allclose(edges, CANONICAL_EDGES, rtol=0, atol=2e-12):
        raise ValueError(f"{name}: expected canonical 0..12 MeV / 5 keV axes")


def _dense(values: Any) -> np.ndarray:
    return values.toarray() if sparse.issparse(values) else np.asarray(values)


def validate_moments(counts: Any, sumw: Any, sumw2: Any, name: str = "moments") -> None:
    """Check moment support, integer counts and Cauchy bounds in bounded blocks.

    Zero-weight proposal events are legal (n>0, W=W2=0). Near-bound floating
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
    variance = np.divide(numerator, rows[:, None], out=np.zeros_like(w), where=rows[:, None] > 0)
    np.divide(variance, rows[:, None], out=variance, where=rows[:, None] > 0)
    if not np.all(np.isfinite(p)) or not np.all(np.isfinite(variance)):
        raise ValueError("Nonfinite normalized probabilities/variances")
    return p, variance


def new_output(path: Path) -> None:
    """Validate that path is a new file in an existing, non-symlink directory."""
    if os.path.lexists(path):
        raise FileExistsError(f"Refusing to overwrite existing output or symlink {path}")
    for parent in path.parents:
        if parent.is_symlink():
            raise ValueError(f"Refusing output through symlink directory {parent}")
    if not path.parent.is_dir():
        raise FileNotFoundError(f"Output directory does not exist: {path.parent}")


def publish_new(partial: Path, output: Path) -> None:
    """Atomically publish a temporary file without clobbering an existing path."""
    new_output(output)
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
    os.link(partial, output, follow_symlinks=False)
    partial.unlink()
