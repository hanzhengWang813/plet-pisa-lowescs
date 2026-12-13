#!/usr/bin/env python
"""从池化数据集 pisa_L1.parquet 提取「每年 × 每国家」的低 ESCS 学生。

定义
  low25 = s_ESCS <= 该 (周期 × 体系) 内的加权第 25 百分位，权重 k_w
  只用 ESCS 非缺失且权重有效者参与分位计算

输出
  work/pool/lowescs_all.parquet        四周期合并后的低 ESCS 全变量子集
  work/pool/lowescs_{cy}.parquet       分周期
  work/pool/lowescs_summary.csv        每周期每体系：n、切点、加权占比、成绩缺口
  work/pool/lowescs_meta.json          汇总
"""
import os, json, numpy as np, pandas as pd

POOL = os.environ.get("PISA_POOL", os.path.abspath("data/work/pool"))
CYC = ["2015", "2018", "2022", "2025"]


def wavg(v, ww):
    m = v.notna().to_numpy() & (ww.to_numpy() > 0)
    if m.sum() == 0:
        return np.nan
    return float(np.average(v.to_numpy()[m], weights=ww.to_numpy()[m]))


def wq(x, w, q=0.25):
    o = np.argsort(x, kind="stable")
    x = x[o]; w = w[o]
    c = np.cumsum(w)
    if c[-1] <= 0:
        return np.nan
    return float(np.interp(q, c / c[-1], x))


P = pd.read_parquet(f"{POOL}/pisa_L1.parquet")
print(f"读入 {P.shape[0]:,} × {P.shape[1]}", flush=True)

x = P["s_ESCS"].to_numpy(np.float64)
w = P["k_w"].to_numpy(np.float64)
gid = P.groupby(["k_CYC", "k_CNT"], observed=True, sort=True).ngroup().to_numpy()

# 按组计算加权 P25（排序后分段，避免 Python 循环逐行）
o = np.argsort(gid, kind="stable")
gs, xs, ws = gid[o], x[o], w[o]
K = int(gs[-1]) + 1
bounds = np.searchsorted(gs, np.arange(K + 1))
cut_sorted = np.full(len(P), np.nan)
for k in range(K):
    lo, hi = bounds[k], bounds[k + 1]
    if hi <= lo:
        continue
    xk, wk = xs[lo:hi], ws[lo:hi]
    m = ~np.isnan(xk) & (wk > 0)
    if m.sum() == 0:
        continue
    cut_sorted[lo:hi] = wq(xk[m], wk[m], 0.25)
cut = np.empty(len(P), np.float64)
cut[o] = cut_sorted

P["cut25"] = cut
P["low25"] = (P["s_ESCS"] <= P["cut25"]).fillna(False)
print(f"切点缺失组 {int(np.isnan(cut).sum()):,}；低 ESCS 学生 {int(P.low25.sum()):,}", flush=True)

# ---------- 每周期每体系汇总 ----------
rows = []
for (cy, cnt), g in P.groupby(["k_CYC", "k_CNT"], observed=True, sort=True):
    lo = g[g.low25]
    hi = g[~g.low25]
    wl, wh = lo.k_w.sum(), hi.k_w.sum()
    rows.append(dict(
        CYC=int(cy), CNT=str(cnt), n=len(g), n_low=len(lo),
        share_unw=len(lo) / max(len(g), 1),
        share_w=float(wl / (wl + wh)) if (wl + wh) > 0 else np.nan,
        cut25=float(g.cut25.iloc[0]),
        escs_mean_w=wavg(g.s_ESCS, g.k_w),
        y_low=wavg(lo.y_scie, lo.k_w),
        y_high=wavg(hi.y_scie, hi.k_w),
    ))
S = pd.DataFrame(rows)
S["gap"] = S.y_high - S.y_low
S.to_csv(f"{POOL}/lowescs_summary.csv", index=False, encoding="utf-8-sig")

# ---------- 保存 ----------
L = P[P.low25].reset_index(drop=True)
for cy in CYC:
    L[L.k_CYC == int(cy)].to_parquet(f"{POOL}/lowescs_{cy}.parquet", index=False)
L.to_parquet(f"{POOL}/lowescs_all.parquet", index=False)
print(f"低 ESCS 子集 {L.shape[0]:,} × {L.shape[1]}", flush=True)

meta = {
    "rule": "low25 = s_ESCS <= (CYC x CNT) 内加权 P25，权重 k_w",
    "total_rows": int(len(P)),
    "total_low": int(len(L)),
    "share_overall_unw": float(len(L) / len(P)),
    "by_cyc": {},
}
for cy in CYC:
    p = P[P.k_CYC == int(cy)]
    lp = p[p.low25]
    hp = p[~p.low25]
    yl, yh = wavg(lp.y_scie, lp.k_w), wavg(hp.y_scie, hp.k_w)
    meta["by_cyc"][cy] = dict(
        n=int(len(p)), n_low=int(len(lp)),
        cty=int(S[S.CYC == int(cy)].shape[0]),
        share_w_pooled=float(lp.k_w.sum() / p.k_w.sum()),
        share_w_country_mean=float(S[S.CYC == int(cy)].share_w.mean()),
        cut_median=float(S[S.CYC == int(cy)].cut25.median()),
        y_low_w=yl, y_high_w=yh, gap_w=float(yh - yl),
        gap_country_median=float(S[S.CYC == int(cy)].gap.median()),
    )

json.dump(meta, open(f"{POOL}/lowescs_meta.json", "w"), ensure_ascii=False, indent=1)
print("\n=== 汇总口径 ===")
for cy in CYC:
    m = meta["by_cyc"][cy]
    print(f"{cy}: n_low {m['n_low']:,}  加权占比 {m['share_w_pooled']:.4f}  "
          f"低组均分 {m['y_low_w']:.1f}  高组 {m['y_high_w']:.1f}  缺口 {m['gap_w']:.1f}")

print("\n=== 分周期 ===")
print(S.groupby("CYC").agg(cty=("CNT", "nunique"), n=("n", "sum"), n_low=("n_low", "sum"),
                           share_w=("share_w", "mean"), cut=("cut25", "median"),
                           gap=("gap", "median")).to_string())
print(f"\n合计低 ESCS {len(L):,} 人，占全样本 {len(L)/len(P):.4f}")
