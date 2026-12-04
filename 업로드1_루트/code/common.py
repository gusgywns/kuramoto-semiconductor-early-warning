"""공통 함수: 설정·주가 읽기, 위상 추출(영위상/인과), 오더 파라미터, 사건 탐지, 경보."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from numpy.lib.stride_tricks import sliding_window_view
from scipy import signal

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = ROOT / "figures"
RES.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)

# 그림 색 (dataviz 기본 팔레트, 라이트 모드)
C_BLUE, C_ORANGE, C_AQUA, C_VIOLET = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6"
C_INK, C_INK2, C_GRID, C_BAND = "#0b0b0b", "#52514e", "#e4e3df", "#d9d8d3"


def load_cfg() -> dict:
    return yaml.safe_load(open(ROOT / "code" / "config.yaml", encoding="utf8"))


def load_prices(cfg: dict) -> pd.DataFrame:
    px = pd.read_csv(ROOT / "data" / "prices_adjclose.csv", index_col=0, parse_dates=True)
    cal = px[cfg["data"]["calendar"]].dropna().index      # ^SOX 거래일 달력
    return px.loc[cal]


def log_returns(px: pd.DataFrame) -> pd.DataFrame:
    """로그수익률. 가격이 없는 날(및 그 다음 날)은 NaN — 보간하지 않는다."""
    return np.log(px).diff()


def bandpass_sos(band_days, order: int):
    """통과 주기 [P_short, P_long] 거래일 → Butterworth 대역통과(sos). 표본주파수 1/일."""
    p_short, p_long = band_days
    return signal.butter(order, [1.0 / p_long, 1.0 / p_short], btype="bandpass", fs=1.0, output="sos")


def _warmup_mask(x: np.ndarray, warmup: int) -> np.ndarray:
    """유효 수익률이 warmup 개 쌓인 뒤부터 True."""
    return np.cumsum(~np.isnan(x)) >= warmup


def phase_zero(x: np.ndarray, sos, warmup: int) -> np.ndarray:
    """그림 전용: 전체 구간 영위상 필터(sosfiltfilt) + Hilbert. 미래 정보를 사용함."""
    th = np.full(len(x), np.nan)
    ok = ~np.isnan(x)
    if ok.sum() < max(warmup, 30):
        return th
    i0, i1 = np.argmax(ok), len(ok) - np.argmax(ok[::-1])   # 첫·마지막 유효 위치
    seg = np.nan_to_num(x[i0:i1])
    y = signal.sosfiltfilt(sos, seg)
    th[i0:i1] = np.angle(signal.hilbert(y))
    th[~ok] = np.nan
    th[~_warmup_mask(x, warmup)] = np.nan
    return th


def _analytic_kernel(W: int) -> np.ndarray:
    h = np.zeros(W)
    h[0] = 1.0
    if W % 2 == 0:
        h[W // 2] = 1.0
        h[1:W // 2] = 2.0
    else:
        h[1:(W + 1) // 2] = 2.0
    return h


def phase_causal(x: np.ndarray, sos, W: int) -> np.ndarray:
    """인과적 위상 (ecHT, Schreglmann et al. 2021).

    각 t에 대해 x[t-W+1..t] 만 사용: FFT로 해석신호를 만들고, 인과(단방향) Butterworth
    대역통과를 해석신호에 적용한 뒤 마지막 표본의 각도를 θ(t)로 둔다.
    창 안에 결측이 하나라도 있으면 NaN (→ 그날 r 계산에서 제외).
    """
    T = len(x)
    th = np.full(T, np.nan)
    if T < W:
        return th
    win = sliding_window_view(x, W)                      # 행 k 는 위치 k+W-1 에서 끝남
    bad = np.isnan(win).any(axis=1)
    w = np.where(np.isnan(win), 0.0, win)
    w = w - w.mean(axis=1, keepdims=True)
    z = np.fft.ifft(np.fft.fft(w, axis=1) * _analytic_kernel(W), axis=1)
    zf = signal.sosfilt(sos, z, axis=1)
    ph = np.angle(zf[:, -1])
    ph[bad] = np.nan
    th[W - 1:] = ph
    return th


def phases(ret: pd.DataFrame, cols, band, method: str, cfg: dict) -> pd.DataFrame:
    pc = cfg["phase"]
    sos = bandpass_sos(band, pc["filter"]["order"])
    out = {}
    for c in cols:
        x = ret[c].to_numpy(float)
        if method == "causal":
            out[c] = phase_causal(x, sos, pc["causal"]["window"])
            out[c][~_warmup_mask(x, pc["warmup_valid_returns"])] = np.nan
        else:
            out[c] = phase_zero(x, sos, pc["warmup_valid_returns"])
    return pd.DataFrame(out, index=ret.index)


def order_parameter(theta: pd.DataFrame, min_n: int = 10) -> pd.DataFrame:
    """r e^{iψ} = (1/N_t) Σ_j e^{iθ_j}, 그날 유효한 종목만 사용."""
    z = np.exp(1j * theta.to_numpy())
    n = (~np.isnan(theta.to_numpy())).sum(axis=1)
    m = np.nansum(np.where(np.isnan(z), 0, z), axis=1) / np.where(n > 0, n, np.nan)
    df = pd.DataFrame({"r": np.abs(m), "psi": np.angle(m), "N": n}, index=theta.index)
    df.loc[df["N"] < min_n, ["r", "psi"]] = np.nan
    return df


def rolling_var(s: pd.Series, w: int) -> pd.Series:
    return s.rolling(w, min_periods=w).var()


def alarms(idx: pd.Series, lookback: int, q: float, min_hist: int) -> pd.Series:
    """지수(t) > 직전 lookback 일(t-lookback..t-1) 분포의 q 분위수. 판정 불가일은 NaN."""
    thr = idx.shift(1).rolling(lookback, min_periods=max(min_hist, lookback)).quantile(q)
    a = (idx > thr).astype(float)
    a[thr.isna() | idx.isna()] = np.nan
    return a


def detect_events(s: pd.Series, rise: float, drop: float) -> pd.DataFrame:
    """랠리(저점 대비 +rise) 후 붕괴(고점 대비 -drop). 사건일 = 고점."""
    v, d = s.to_numpy(float), s.index
    ev, state = [], "seek"
    trough_i = 0
    peak_i = rally_i = None
    for i in range(len(v)):
        if state == "seek":
            if v[i] < v[trough_i]:
                trough_i = i
            if v[i] >= v[trough_i] * (1 + rise):
                state, peak_i, rally_i = "rally", i, i
        else:
            if v[i] > v[peak_i]:
                peak_i = i
            if v[i] <= v[peak_i] * (1 - drop):
                ev.append(dict(trough_date=d[trough_i], rally_confirm_date=d[rally_i],
                               peak_date=d[peak_i], crash_confirm_date=d[i],
                               trough_px=v[trough_i], peak_px=v[peak_i],
                               rally_gain=v[peak_i] / v[trough_i] - 1))
                state = "seek"
                trough_i = peak_i + int(np.argmin(v[peak_i:i + 1]))
    out = pd.DataFrame(ev)
    if len(out):  # 붕괴 이후 다음 랠리 확인 전까지의 최대 낙폭(참고용)
        mdd = []
        for k, e in out.iterrows():
            end = out["rally_confirm_date"].iloc[k + 1] if k + 1 < len(out) else d[-1]
            seg = s.loc[e["peak_date"]:end]
            mdd.append(seg.min() / e["peak_px"] - 1)
        out["max_drawdown_until_next_rally"] = mdd
    status = dict(state=state, last_trough=d[trough_i],
                  last_peak=d[peak_i] if state == "rally" else None)
    return out, status


def setup_matplotlib():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": ["Malgun Gothic", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9,
        "axes.edgecolor": C_INK2, "axes.labelcolor": C_INK, "xtick.color": C_INK2,
        "ytick.color": C_INK2, "axes.grid": True, "grid.color": C_GRID,
        "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
        "lines.linewidth": 1.4, "legend.frameon": False, "savefig.dpi": 200,
        "figure.dpi": 110, "savefig.bbox": "tight",
    })
    return plt
