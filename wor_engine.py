import numpy as np
import pandas as pd
from scipy.stats import theilslopes
from scipy.linalg import cho_factor, cho_solve


def compute_qo_qw(df: pd.DataFrame, mode: str,
                   date_col="Tanggal", ql_col="Q liquid (BPD)", wc_col="Water cut (%)",
                   qo_col="Qo (BPD)", qw_col="Qw (BPD)"):
    d = df.copy()

    if mode == "liquid_wc":
        d["Qo"] = d[ql_col] * (1 - d[wc_col] / 100.0)
        d["Qw"] = d[ql_col] * (d[wc_col] / 100.0)
    elif mode == "qo_qw":
        d["Qo"] = d[qo_col]
        d["Qw"] = d[qw_col]
    else:
        raise ValueError("mode harus 'liquid_wc' atau 'qo_qw'")

    d = d.rename(columns={date_col: "date"})
    d["date"] = pd.to_datetime(d["date"])
    d = d.sort_values("date").reset_index(drop=True)

    d["WOR"] = np.where(d["Qo"] > 0, d["Qw"] / d["Qo"], np.nan)

    return d[["date", "Qo", "Qw", "WOR"]]


def days_since_start(dates: pd.Series) -> np.ndarray:
    dates = pd.to_datetime(dates)
    t0 = dates.iloc[0]
    return (dates - t0).dt.days.to_numpy(dtype=float)


def _whittaker_henderson_smooth(t: np.ndarray, y: np.ndarray, lam: float = 10.0, diff_order: int = 2):
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(t)
    dt = np.diff(t)
    dt[dt <= 0] = 1e-6

    if diff_order == 1:
        D = np.zeros((n - 1, n))
        for i in range(n - 1):
            D[i, i] = -1.0 / dt[i]
            D[i, i + 1] = 1.0 / dt[i]
    else:
        D = np.zeros((n - 2, n))
        for j in range(n - 2):
            i = j + 1
            h1 = dt[i - 1]
            h2 = dt[i]
            denom = h1 * h2 * (h1 + h2)
            D[j, i - 1] = 2.0 * h2 / denom
            D[j, i] = -2.0 * (h1 + h2) / denom
            D[j, i + 1] = 2.0 * h1 / denom

    A = np.eye(n) + lam * (D.T @ D)
    s = np.linalg.solve(A, y)
    return s


def differentiate_simple(t: np.ndarray, wor: np.ndarray, lam: float = 10.0, diff_order: int = 2,
                          smoothing: bool = True):
    t = np.asarray(t, dtype=float)
    wor = np.asarray(wor, dtype=float)
    n = len(t)

    if smoothing:
        wor_smoothed = _whittaker_henderson_smooth(t, wor, lam=lam, diff_order=diff_order)
        source = wor_smoothed
    else:
        wor_smoothed = wor.copy()
        source = wor

    wor_prime = np.zeros(n)
    wor_prime[0] = (source[1] - source[0]) / (t[1] - t[0])
    wor_prime[-1] = (source[-1] - source[-2]) / (t[-1] - t[-2])
    for i in range(1, n - 1):
        wor_prime[i] = (source[i + 1] - source[i - 1]) / (t[i + 1] - t[i - 1])

    return wor_smoothed, wor_prime


def differentiate_tvr(t: np.ndarray, wor: np.ndarray, alpha: float = 0.5,
                       max_iter: int = 2000, eps: float = 1e-6, tol: float = 1e-4):
    t = np.asarray(t, dtype=float)
    wor = np.asarray(wor, dtype=float)
    n = len(t)
    dt = np.diff(t)
    dt[dt <= 0] = 1e-6

    b = wor - wor[0]

    A = np.zeros((n, n))
    for i in range(1, n):
        for j in range(1, i + 1):
            A[i, j - 1] += 0.5 * dt[j - 1]
            A[i, j] += 0.5 * dt[j - 1]

    t_safe = np.concatenate([[t[0]], t[0] + np.cumsum(dt)])
    x = np.gradient(wor, t_safe)

    AtA = A.T @ A
    Atb = A.T @ b

    idx = np.arange(n - 1)
    n_used = max_iter
    converged = False
    for k in range(max_iter):
        Dx = x[1:] - x[:-1]
        w = 1.0 / np.sqrt(Dx ** 2 + eps)
        L = np.zeros((n, n))
        L[idx, idx] += w
        L[idx + 1, idx + 1] += w
        L[idx, idx + 1] = -w
        L[idx + 1, idx] = -w
        M = AtA + alpha * L
        try:
            chol = cho_factor(M)
            x_new = cho_solve(chol, Atb)
        except np.linalg.LinAlgError:
            x_new = np.linalg.lstsq(M, Atb, rcond=None)[0]
        delta = np.linalg.norm(x_new - x)
        x = x_new
        if delta < tol:
            n_used = k + 1
            converged = True
            break

    wor_reconstructed = wor[0] + A @ x
    info = {"n_iter_used": n_used, "converged": converged, "max_iter": max_iter}
    return wor_reconstructed, x, info


def classify_mechanism(t: np.ndarray, wor: np.ndarray, wor_prime: np.ndarray,
                        min_points: int = 4, confidence: float = 0.95):
    t = np.asarray(t, dtype=float)
    wor = np.asarray(wor, dtype=float)
    wor_prime = np.asarray(wor_prime, dtype=float)

    mask_wor = wor > 0

    result = {"slope_wor": None, "slope_worp": None,
              "worp_ci_low": None, "worp_ci_high": None, "label": "Data tidak cukup"}

    if mask_wor.sum() < min_points or len(t) < min_points:
        return result

    slope_wor, _, _, _ = theilslopes(np.log10(wor[mask_wor]), t[mask_wor], alpha=confidence)
    slope_worp, _, lo_worp, hi_worp = theilslopes(wor_prime, t, alpha=confidence)

    result["slope_wor"] = slope_wor
    result["slope_worp"] = slope_worp
    result["worp_ci_low"] = lo_worp
    result["worp_ci_high"] = hi_worp

    is_flat = lo_worp <= 0 <= hi_worp

    if is_flat:
        label = "Near-wellbore (indikasi shifting OWC / mekanisme dekat lubang sumur)"
    elif slope_wor > 0 and slope_worp > 0:
        label = "Multilayer Channeling"
    elif slope_wor > 0 and slope_worp < 0:
        label = "Water Coning"
    else:
        label = "Pola tidak khas / perlu data lebih panjang"

    result["label"] = label
    return result


def drop_undefined_wor(d: pd.DataFrame):
    ok = np.isfinite(d["WOR"].to_numpy(dtype=float))
    return d[ok].reset_index(drop=True), int((~ok).sum())


def count_duplicate_dates(d: pd.DataFrame) -> int:
    return int(d["date"].duplicated().sum())
