"""5단계: 결합 강도 K_I, K_S, K_E 추정 (분기별 롤링 pooled OLS) + 블록 부트스트랩 + 대조군.

Δθ_i(t) = ω_i + K_I r_{I,-i} sin(ψ_{I,-i} − θ_i) + K_S Σ_{j∈S} a_ij sin(θ_j − θ_i)
          + K_E Σ_{j∈E(t)} a_ij sin(θ_j − θ_i) + ε_i

사용: python 05_coupling.py [version ...]   (기본: 모든 버전)
버전: main | win63 | win125 | win500 | lapse_hold | anon_swap | anon_intc | anon_none |
      qcom20 | qcom30 | aux
결과: results/coupling_<version>.csv, results/coupling_summary.json, figures/fig5_coupling.*
"""
import json
import sys

import numpy as np
import pandas as pd

from common import C_BAND, C_BLUE, C_INK2, C_ORANGE, FIG, RES, ROOT, load_cfg, setup_matplotlib

cfg = load_cfg()
cc = cfg["coupling"]
S = cfg["data"]["S"]
G = cfg["data"]["G"]
SEED = cfg["meta"]["random_seed"]

VERSIONS = {
    "main":        dict(window=cc["window"], band="main", value="value_main", lapse="zero"),
    "win63":       dict(window=63, band="main", value="value_main", lapse="zero"),
    "win125":      dict(window=125, band="main", value="value_main", lapse="zero"),
    "win500":      dict(window=500, band="main", value="value_main", lapse="zero"),
    "lapse_hold":  dict(window=cc["window"], band="main", value="value_main", lapse="hold"),
    "anon_swap":   dict(window=cc["window"], band="main", value="value_anon_swap", lapse="zero"),
    "anon_intc":   dict(window=cc["window"], band="main", value="value_anon_intc", lapse="zero"),
    "anon_none":   dict(window=cc["window"], band="main", value="value_anon_none", lapse="zero"),
    "qcom20":      dict(window=cc["window"], band="main", value="value_qcom20", lapse="zero"),
    "qcom30":      dict(window=cc["window"], band="main", value="value_qcom30", lapse="zero"),
    "aux":         dict(window=cc["window"], band="aux", value="value_main", lapse="zero"),
}

# ---------------- 데이터 ----------------
tab_all = pd.read_csv(ROOT / "data" / "aij_table.csv", parse_dates=["filing_date"])
FILINGS = {s: sorted(tab_all.loc[tab_all["supplier"] == s, "filing_date"].unique()) for s in cfg["data"]["S"]}
tab = tab_all[tab_all["role"].isin(["S", "E"])]
E_nodes = sorted(tab.loc[tab["role"] == "E", "customer_node"].unique())
NODES = S + E_nodes                    # 열 순서: S 10개 + E 노드
nid = {n: k for k, n in enumerate(NODES)}


def load_theta(band):
    th = pd.read_csv(RES / f"phases_causal_{band}.csv", index_col=0, parse_dates=True)
    return th


def build_A(dates: pd.DatetimeIndex, value_col: str, lapse: str) -> np.ndarray:
    """일별 a_ij(t): 공급사 i의 가장 최근 공시(제출일 ≤ t)의 벡터. 공시 이전은 NaN."""
    T = len(dates)
    A = np.full((T, len(S), len(NODES)), np.nan)
    hold = 252   # config aij.lapse_alt: 직전 값을 1년(252거래일) 더 유지
    for i, sup in enumerate(S):
        sub = tab[tab["supplier"] == sup]
        filings = FILINGS[sup]          # S/E 고객이 없는 갱신 공시도 포함 (그때는 0 벡터)
        if not filings:
            A[:, i, :] = 0.0       # 10% 이상 고객 공시가 전혀 없는 회사
            continue
        prev_vec = None
        holds = []                       # (시작 위치, 노드, 유지할 값)
        for k, fd in enumerate(filings):
            vec = np.zeros(len(NODES))
            for _, rw in sub[sub["filing_date"] == fd].iterrows():
                v = rw[value_col]
                if pd.notna(v):
                    vec[nid[rw["customer_node"]]] = v
            start = dates.searchsorted(pd.Timestamp(fd))
            end = dates.searchsorted(pd.Timestamp(filings[k + 1])) if k + 1 < len(filings) else T
            A[start:end, i, :] = vec
            if prev_vec is not None:
                for j in np.where((vec == 0) & (prev_vec > 0))[0]:
                    holds.append((start, j, prev_vec[j]))
            prev_vec = vec
        if lapse == "hold":
            # 끊긴(0) 고객은 끊긴 공시의 제출일부터 252거래일 동안 직전 값 유지 — 이후 공시가 나와도
            # 그 공시에서 0인 동안은 계속 유지(새 양수 값이 공시되면 그 값이 우선)
            for start, j, v in holds:
                seg = A[start:min(start + hold, T), i, j]
                A[start:min(start + hold, T), i, j] = np.where(seg == 0, v, seg)
    return A


def wrap(x):
    return (x + np.pi) % (2 * np.pi) - np.pi


def design(theta: pd.DataFrame, A: np.ndarray):
    """회귀용 배열: y[t,i], X[t,i,3] (K_I, K_S, K_E 순). t는 θ(t+1)까지 있는 날."""
    thG = theta[G].to_numpy()
    zG = np.exp(1j * thG)
    valid = ~np.isnan(thG)
    zsum = np.where(valid, zG, 0).sum(axis=1)
    nG = valid.sum(axis=1)
    thS = theta[S].to_numpy()
    thN = theta[NODES].to_numpy()
    T = len(theta)
    y = np.full((T, len(S)), np.nan)
    y[:-1] = wrap(thS[1:] - thS[:-1])
    X = np.full((T, len(S), 3), np.nan)
    for i, s in enumerate(S):
        zi = np.exp(1j * thS[:, i])
        own = ~np.isnan(thS[:, i])
        z_mi = (zsum - np.where(own, zi, 0)) / (nG - own)          # i 제외 업계 평균장
        X[:, i, 0] = np.imag(z_mi * np.exp(-1j * thS[:, i]))      # r sin(ψ − θ_i)
        diff = np.sin(thN - thS[:, [i]])                           # sin(θ_j − θ_i)
        w = A[:, i, :].copy()
        w[:, nid[s]] = 0.0
        diff = np.where(np.isnan(diff) & ~np.isnan(thS[:, [i]]), 0.0, diff)  # 위상 없는 고객 노드는 기여 0
        cS = w[:, :len(S)] * diff[:, :len(S)]
        cE = w[:, len(S):] * diff[:, len(S):]
        X[:, i, 1] = cS.sum(axis=1)
        X[:, i, 2] = cE.sum(axis=1) if len(E_nodes) else 0.0
    return y, X


def within_ols(y, X, cols=(0, 1, 2)):
    """종목별 상수항(ω_i)을 빼는 within 추정. y:(n,10) X:(n,10,3) (결측 포함 가능)."""
    Xc = X[:, :, list(cols)]
    ok = ~np.isnan(y) & ~np.isnan(Xc).any(axis=2)
    yy = np.where(ok, y, np.nan)
    yd = yy - np.nanmean(yy, axis=0, keepdims=True)
    Xd = np.where(ok[:, :, None], Xc, np.nan)
    Xd = Xd - np.nanmean(Xd, axis=0, keepdims=True)
    ys, Xs = yd[ok], Xd[ok]
    keep = Xs.std(axis=0) > 0
    beta = np.full(len(cols), np.nan)
    if ok.sum() < 30 or not keep.any():
        return beta, np.nan, ok
    b, *_ = np.linalg.lstsq(Xs[:, keep], ys, rcond=None)
    beta[keep] = b
    res = ys - Xs[:, keep] @ b
    return beta, float(res @ res), ok


def rss_by_eq(y, X, cols, eq):
    """같은 within 추정 후 특정 식(eq)의 잔차제곱합."""
    beta, _, ok = within_ols(y, X, cols)
    Xc = X[:, :, list(cols)]
    yd = np.where(ok, y, np.nan); yd = yd - np.nanmean(yd, axis=0, keepdims=True)
    Xd = np.where(ok[:, :, None], Xc, np.nan); Xd = Xd - np.nanmean(Xd, axis=0, keepdims=True)
    b = np.nan_to_num(beta)
    res = yd - np.einsum("tik,k->ti", np.nan_to_num(Xd), b)
    return float(np.nansum(res[:, eq] ** 2))


def quarter_starts(dates):
    qs = []
    for y in range(2018, 2027):
        for m in (1, 4, 7, 10):
            k = dates.searchsorted(pd.Timestamp(y, m, 1))
            if k < len(dates):
                qs.append(k)
    return sorted(set(qs))


def block_boot(y, X, rng, B, block):
    n = len(y)
    nb = int(np.ceil(n / block))
    out = np.full((B, 3), np.nan)
    for b in range(B):
        st = rng.integers(0, n - block + 1, nb)
        idx = (st[:, None] + np.arange(block)[None, :]).ravel()[:n]
        out[b] = within_ols(y[idx], X[idx])[0]
    return out


def shuffle_X(A_win, rng):
    """각 i의 가중치 벡터를 S∪E(t)\\{i} 노드 사이에서 무작위 재배치 (창 전체에 같은 순열).
    E(t)는 그 창에서 실제로 어떤 공급사의 양의 가중치를 가진 E 노드만 포함한다."""
    Aw = A_win.copy()
    e_act = [len(S) + k for k in range(len(E_nodes)) if np.nanmax(A_win[:, :, len(S) + k], initial=0) > 0]
    pool = list(range(len(S))) + e_act
    for i in range(len(S)):
        others = [k for k in pool if k != i]
        perm = rng.permutation(others)
        Aw[:, i, others] = A_win[:, i, perm]
        drop = [k for k in range(len(NODES)) if k not in pool and k != i]
        Aw[:, i, drop] = np.where(np.isnan(A_win[:, i, drop]), np.nan, 0.0)
    return Aw


def fit_version(name, opts, do_inference=True):
    theta = load_theta(opts["band"])
    dates = theta.index
    A = build_A(dates, opts["value"], opts["lapse"])
    y, X = design(theta, A)
    # 역방향: 식 i에 a_ji (j∈S) 사용, E 항 없음
    A_rev = np.zeros_like(A)
    A_rev[:, :, :len(S)] = np.nan_to_num(np.transpose(A[:, :, :len(S)], (0, 2, 1)))
    _, X_rev = design(theta, A_rev)
    # 대조군·역방향은 실제 추정과 같은 (t, i) 표본만 쓰도록 y를 가린다
    ok_fwd = ~np.isnan(y) & ~np.isnan(X).any(axis=2)
    y_m = np.where(ok_fwd, y, np.nan)
    rng = np.random.default_rng(SEED)
    W = opts["window"]
    rows = []
    for q in quarter_starts(dates):
        lo = q - 1 - W                     # (t, t+1) 쌍이 모두 분기 시작 전
        if lo < 0:
            continue
        sl = slice(lo, q - 1)
        yw, Xw = y[sl], X[sl]
        beta, rss, ok = within_ols(yw, Xw)
        _, rss_noE, _ = within_ols(yw, Xw, cols=(0, 1))
        row = dict(quarter_start=dates[q].date(), window=W, n_obs=int(ok.sum()),
                   complete=bool(ok.sum() >= 0.9 * W * len(S)),   # 창의 90% 이상 유효해야 요약에 포함
                   K_I=beta[0], K_S=beta[1], K_E=beta[2],
                   resid_var_reduction_E=(rss_noE - rss) / rss_noE if rss_noE else np.nan)
        for s in ("AMKR", "QCOM"):
            e = S.index(s)
            r0 = rss_by_eq(yw, Xw, (0, 1), e)
            r1 = rss_by_eq(yw, Xw, (0, 1, 2), e)
            row[f"resid_var_reduction_E_{s}"] = (r0 - r1) / r0 if r0 else np.nan
        if do_inference:
            bt = block_boot(yw, Xw, rng, cc["bootstrap"]["reps"], cc["bootstrap"]["block"])
            a = (1 - cc["bootstrap"]["ci"]) / 2
            for k, nm in enumerate(("K_I", "K_S", "K_E")):
                row[f"{nm}_lo"], row[f"{nm}_hi"] = np.nanquantile(bt[:, k], [a, 1 - a])
            # 섞은 행렬 대조군
            ks = []
            for _ in range(cc["placebo"]["shuffle"]["reps"]):
                Aw = shuffle_X(A[sl], rng)
                _, Xp = design(theta.iloc[sl], Aw)
                bp = within_ols(y_m[sl], Xp)[0]
                ks.append(bp[1:])
            ks = np.array(ks)
            row["K_S_shuffle_mean"] = np.nanmean(ks[:, 0])
            row["K_S_shuffle_p"] = (np.sum(ks[:, 0] >= beta[1]) + 1) / (len(ks) + 1)
            row["K_E_shuffle_mean"] = np.nanmean(ks[:, 1])
            row["K_E_shuffle_p"] = (np.sum(ks[:, 1] >= beta[2]) + 1) / (len(ks) + 1) if not np.isnan(beta[2]) else np.nan
            row["K_S_reverse"] = within_ols(y_m[sl], X_rev[sl], cols=(0, 1))[0][1]
        rows.append(row)
    df = pd.DataFrame(rows)
    # 전 기간 pooled 추정 (2017-01 ~ 끝) — 요약용
    a0 = dates.searchsorted(pd.Timestamp(cfg["data"]["analysis_start"]))
    full = within_ols(y[a0:-1], X[a0:-1])[0]
    df.attrs["full_sample"] = dict(zip(("K_I", "K_S", "K_E"), map(float, full)))
    if do_inference:
        bt = block_boot(y[a0:-1], X[a0:-1], rng, cc["bootstrap"]["reps"], cc["bootstrap"]["block"])
        df.attrs["full_sample_ci"] = {nm: [float(v) for v in np.nanquantile(bt[:, k], [0.025, 0.975])]
                                      for k, nm in enumerate(("K_I", "K_S", "K_E"))}
        ks = []
        for _ in range(cc["placebo"]["shuffle"]["reps"]):
            _, Xp = design(theta, shuffle_X(A, rng))
            ks.append(within_ols(y_m[a0:-1], Xp[a0:-1])[0][1:])
        ks = np.array(ks)
        df.attrs["full_sample_shuffle"] = dict(
            K_S_mean=float(np.nanmean(ks[:, 0])), K_S_q975=float(np.nanquantile(ks[:, 0], .975)),
            K_S_p=float((np.sum(ks[:, 0] >= full[1]) + 1) / (len(ks) + 1)),
            K_E_mean=float(np.nanmean(ks[:, 1])), K_E_q975=float(np.nanquantile(ks[:, 1], .975)),
            K_E_p=float((np.sum(ks[:, 1] >= full[2]) + 1) / (len(ks) + 1)))
        df.attrs["full_sample_reverse_K_S"] = float(within_ols(y_m[a0:-1], X_rev[a0:-1], cols=(0, 1))[0][1])
        _, r1, _ = within_ols(y[a0:-1], X[a0:-1])
        _, r0, _ = within_ols(y[a0:-1], X[a0:-1], cols=(0, 1))
        df.attrs["full_sample_resid_var_reduction_E"] = float((r0 - r1) / r0)
        for s in ("AMKR", "QCOM"):
            e = S.index(s)
            q0 = rss_by_eq(y[a0:-1], X[a0:-1], (0, 1), e)
            q1 = rss_by_eq(y[a0:-1], X[a0:-1], (0, 1, 2), e)
            df.attrs[f"full_sample_resid_var_reduction_E_{s}"] = float((q0 - q1) / q0)
    return df


def plot_main():
    plt = setup_matplotlib()
    df = pd.read_csv(RES / "coupling_main.csv", parse_dates=["quarter_start"])
    fig, axs = plt.subplots(3, 1, figsize=(7.2, 4.3), sharex=True)
    for ax, k, lab in zip(axs, ("K_I", "K_S", "K_E"), ("$K_I$ (업계)", "$K_S$ (S 내부)", "$K_E$ (S 밖 나스닥)")):
        ax.fill_between(df["quarter_start"], df[f"{k}_lo"], df[f"{k}_hi"], color=C_BAND, alpha=.8,
                        lw=0, step="post", label="블록 부트스트랩 95% 구간")
        ax.step(df["quarter_start"], df[k], where="post", color=C_BLUE, lw=1.5, label="추정값")
        if k != "K_I":
            ax.step(df["quarter_start"], df[f"{k}_shuffle_mean"], where="post", color=C_INK2, lw=1, ls=":",
                    label="섞은 행렬 평균")
        if k == "K_S":
            ax.step(df["quarter_start"], df["K_S_reverse"], where="post", color=C_ORANGE, lw=1, ls="--",
                    label="방향 뒤집은 행렬")
        ax.axhline(0, color=C_INK2, lw=.8)
        ax.set_ylabel(lab, fontsize=8)
    h, l = axs[1].get_legend_handles_labels()
    axs[0].legend(h, l, fontsize=7, ncol=4, loc="lower left", bbox_to_anchor=(0, 1.0), borderaxespad=0.2)
    axs[-1].set_xlabel("분기 시작일 (직전 250거래일로 피팅)")
    fig.align_ylabels()
    fig.savefig(FIG / "fig5_coupling.pdf")
    fig.savefig(FIG / "fig5_coupling.png")


if __name__ == "__main__" and sys.argv[1:] == ["plot"]:
    plot_main()
    sys.exit()

if __name__ == "__main__":
    names = sys.argv[1:] or list(VERSIONS)
    summ_path = RES / "coupling_summary.json"
    summary = json.load(open(summ_path)) if summ_path.exists() else {}
    for nm in names:
        df = fit_version(nm, VERSIONS[nm], do_inference=True)
        df.to_csv(RES / f"coupling_{nm}.csv", index=False, float_format="%.6g")
        s = dict(df.attrs)
        s["n_quarters_incomplete_excluded"] = int((~df["complete"]).sum())
        df = df[df["complete"]]
        for k in ("K_I", "K_S", "K_E"):
            s[f"{k}_quarterly_mean"] = float(df[k].mean())
            if f"{k}_lo" in df:
                s[f"{k}_share_ci_above0"] = float((df[f"{k}_lo"] > 0).mean())
                s[f"{k}_share_ci_below0"] = float((df[f"{k}_hi"] < 0).mean())
        if "K_S_shuffle_p" in df:
            s["K_S_share_shuffle_p_lt_05"] = float((df["K_S_shuffle_p"] < 0.05).mean())
            s["K_S_reverse_quarterly_mean"] = float(df["K_S_reverse"].mean())
        s["n_quarters"] = int(len(df))
        s["E_nodes"] = E_nodes
        summary[nm] = s
        print(nm, json.dumps(s, default=float)[:600])
        json.dump(summary, open(summ_path, "w"), indent=1, default=float)

    if "main" in names:
        plt = setup_matplotlib()
        df = pd.read_csv(RES / "coupling_main.csv", parse_dates=["quarter_start"])
        fig, axs = plt.subplots(3, 1, figsize=(7.2, 4.3), sharex=True)
        for ax, k, lab in zip(axs, ("K_I", "K_S", "K_E"),
                              ("$K_I$ (업계 평균장)", "$K_S$ (S 내부 거래처)", "$K_E$ (S 밖 나스닥 거래처)")):
            ax.fill_between(df["quarter_start"], df[f"{k}_lo"], df[f"{k}_hi"], color=C_BAND, alpha=.8,
                            lw=0, step="post", label="블록 부트스트랩 95% 구간")
            ax.step(df["quarter_start"], df[k], where="post", color=C_BLUE, lw=1.5, label="추정값")
            if k != "K_I":
                ax.step(df["quarter_start"], df[f"{k}_shuffle_mean"], where="post", color=C_INK2, lw=1,
                        ls=":", label="섞은 행렬 평균")
            if k == "K_S":
                ax.step(df["quarter_start"], df["K_S_reverse"], where="post", color=C_ORANGE, lw=1,
                        ls="--", label="방향 뒤집은 행렬")
            ax.axhline(0, color=C_INK2, lw=.8)
            ax.set_ylabel(lab)
            ax.legend(fontsize=7, ncol=4, loc="upper left")
        axs[-1].set_xlabel("분기 시작일 (직전 250거래일로 피팅)")
        fig.align_ylabels()
        fig.savefig(FIG / "fig5_coupling.pdf")
        fig.savefig(FIG / "fig5_coupling.png")
