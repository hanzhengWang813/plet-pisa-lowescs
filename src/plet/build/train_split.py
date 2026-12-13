#!/usr/bin/env python
"""在四周期合并的低 ESCS 数据集上，按学校划分训练/验证/测试三段，训练 XGBoost。

协议
----
1. 以学校为单位划分，同一学校的学生只出现在一段，杜绝校内外泄漏。
2. 在每个 (周期 × 体系) 内部分层，按学生数 60/20/20 切线，保证每个国家在每个阶段都有样本，
   使分国评估在测试段仍然成立。
3. 训练段拟合，验证段早停，测试段只在最后一次预测时使用。
4. 主划分 seed=2026 保存模型与完整诊断；另用 5 个 seed 重复，给出测试段指标的波动区间。

目标 y_scie_z = 周期内 × 体系内标准化后的科学成绩。
"""
import os, json, time, argparse
import numpy as np, pandas as pd
import xgboost as xgb
from sklearn.metrics import r2_score

POOL = os.environ.get("PISA_POOL", os.path.abspath("data/work/pool"))
OUT = f"{POOL}/xgb_split"
CYC = ["2015", "2018", "2022", "2025"]
NTHREAD = 24
TAG = "xgb_split"


def wmean(v, w):
    m = np.isfinite(v) & np.isfinite(w) & (w > 0)
    return float(np.average(v[m], weights=w[m])) if m.sum() else np.nan


def metrics(y, p, w=None):
    o = dict(n=int(len(y)), r2=float(r2_score(y, p)),
             rmse=float(np.sqrt(np.mean((y - p) ** 2))),
             mae=float(np.mean(np.abs(y - p))),
             r=float(np.corrcoef(y, p)[0, 1]),
             mean_y=float(np.mean(y)), mean_p=float(np.mean(p)),
             sd_y=float(np.std(y)), sd_p=float(np.std(p)))
    if w is not None:
        m = np.isfinite(w) & (w > 0)
        yw, pw, ww = y[m], p[m], w[m]
        resid = yw - pw
        mu = np.average(yw, weights=ww)
        o["r2_w"] = float(1 - np.average(resid ** 2, weights=ww) /
                          np.average((yw - mu) ** 2, weights=ww))
        o["rmse_w"] = float(np.sqrt(np.average(resid ** 2, weights=ww)))
    return o


def load():
    d = pd.read_parquet(f"{POOL}/lowescs_all.parquet")
    d = d[d.y_scie_z.notna()].reset_index(drop=True)
    sch = d.k_CNTSCHID.to_numpy().astype("float64")
    gid = np.where(np.isfinite(sch), sch, -(np.arange(len(d)) + 1.0))
    d["gid"] = (d.k_CYC.astype("int32").astype(str) + "_" +
                np.round(gid).astype("int64").astype(str))
    return d


def assign_split(d, seed, frac=(0.6, 0.2, 0.2)):
    """在 (周期 × 体系) 内按学校随机排序、按学生累计占比切三段。"""
    g = (d.groupby(["gid", "k_CYC", "k_CNT"], observed=True)
         .size().reset_index(name="n"))
    rng = np.random.default_rng(seed)
    g["u"] = rng.random(len(g))
    g = g.sort_values(["k_CYC", "k_CNT", "u"])
    grp = g.groupby(["k_CYC", "k_CNT"], observed=True)["n"]
    cum = grp.cumsum().to_numpy()
    tot = grp.transform("sum").to_numpy()
    sh = cum / tot
    # 用"切点落在段内"判定，保证每段至少一个学校
    lo = frac[0]
    hi = frac[0] + frac[1]
    g["split"] = np.where(sh <= lo, "train", np.where(sh <= hi, "val", "test"))
    return g[["gid", "n", "split"]]


def make_X(d, cols):
    return np.hstack([d[cols].to_numpy(np.float32).copy(),
                      d[["m_" + c for c in cols]].to_numpy(np.float32).copy()])


def fit_one(d, cols, sp, seed, rounds, depth, lr, save=None):
    X = make_X(d, cols)
    y = d.y_scie_z.to_numpy(np.float32)
    s = sp.to_numpy()
    tr, va, te = s == "train", s == "val", s == "test"
    m = xgb.XGBRegressor(
        n_estimators=rounds, learning_rate=lr, max_depth=depth,
        min_child_weight=25, subsample=0.85, colsample_bytree=0.75,
        reg_lambda=2.0, tree_method="hist", max_bin=128, n_jobs=NTHREAD,
        early_stopping_rounds=80, eval_metric="rmse", random_state=seed)
    t0 = time.time()
    m.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], verbose=False)
    out = {}
    for nm, mask in [("train", tr), ("val", va), ("test", te)]:
        p = m.predict(X[mask]).astype(np.float32)
        out[nm] = metrics(y[mask], p, d.k_w.to_numpy()[mask])
        out[nm]["pred"] = p
    out["best_iter"] = int(m.best_iteration) + 1
    out["sec"] = round(time.time() - t0, 1)
    if save:
        m.save_model(save)
        out["model"] = save
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=4000)
    ap.add_argument("--lr", type=float, default=0.06)
    ap.add_argument("--depth", type=int, default=6)
    ap.add_argument("--seeds", default="2026,7,13,21,42")
    args = ap.parse_args()

    os.makedirs(OUT, exist_ok=True)
    d = load()
    s_all = [c for c in d.columns if c.startswith("s_")]
    c_all = [c for c in d.columns if c.startswith("c_") and d[c].notna().any()]
    cols = s_all + c_all
    print(f"rows {len(d):,}  schools {d.gid.nunique():,}  cols {len(cols)}", flush=True)

    seeds = [int(x) for x in args.seeds.split(",")]
    sweep = {}
    for i, sd in enumerate(seeds):
        sp_school = assign_split(d, sd)
        d2 = d[["gid"]].merge(sp_school, on="gid", how="left")
        sp = pd.Series(d2.split.to_numpy(), index=d.index)
        assert sp.notna().all(), "有学生未分到段"
        cnt = sp.value_counts()
        print(f"\n=== seed {sd}: train {cnt['train']:,} / val {cnt['val']:,} / "
              f"test {cnt['test']:,}", flush=True)
        canonical = (sd == seeds[0])
        r = fit_one(d, cols, sp, sd, args.rounds, args.depth, args.lr,
                    save=f"{OUT}/model.ubj" if canonical else None)
        print(f"  train R2 {r['train']['r2']:.4f}  val R2 {r['val']['r2']:.4f}  "
              f"test R2 {r['test']['r2']:.4f}  (iter {r['best_iter']}, {r['sec']:.0f}s)",
              flush=True)
        sweep[str(sd)] = {k: {kk: vv for kk, vv in r[k].items() if kk != "pred"}
                          for k in ["train", "val", "test"]}
        sweep[str(sd)]["best_iter"] = r["best_iter"]
        sweep[str(sd)]["sec"] = r["sec"]

        if canonical:
            sp.to_frame("split").assign(gid=d.gid).to_csv(
                f"{OUT}/school_split.csv", index=False)
            # 段内诊断
            y = d.y_scie_z.to_numpy(np.float32)
            te = sp.to_numpy() == "test"
            p = np.full(len(d), np.nan, np.float32)
            p[te] = r["test"]["pred"]
            rows = []
            for cy in CYC:
                m = te & (d.k_CYC.astype(str).to_numpy() == cy)
                if m.sum() < 100:
                    continue
                rr = metrics(y[m], p[m], d.k_w.to_numpy()[m])
                rr["CYC"] = cy
                rr["n_country"] = int(d.loc[m, "k_CNT"].nunique())
                rows.append(rr)
            pd.DataFrame(rows).to_csv(f"{OUT}/test_by_cycle.csv", index=False)

            rows = []
            cyv = d.k_CYC.astype(str).to_numpy()
            cnv = d.k_CNT.astype(str).to_numpy()
            for cy in CYC:
                for cn in np.unique(cnv[te & (cyv == cy)]):
                    m = te & (cyv == cy) & (cnv == cn)
                    if m.sum() < 300 or np.var(y[m]) == 0:
                        continue
                    rows.append(dict(CYC=cy, CNT=cn, n=int(m.sum()),
                                     r2=float(r2_score(y[m], p[m])),
                                     r=float(np.corrcoef(y[m], p[m])[0, 1])))
            pd.DataFrame(rows).to_csv(f"{OUT}/test_by_country.csv", index=False)

            pt = p[te]
            q = pd.qcut(pt, 10, labels=False, duplicates="drop")
            dec = (pd.DataFrame(dict(q=q, y=y[te], p=pt, w=d.k_w.to_numpy()[te]))
                   .groupby("q").apply(lambda g: pd.Series(dict(
                       n=len(g), y=wmean(g.y.to_numpy(), g.w.to_numpy()),
                       p=wmean(g.p.to_numpy(), g.w.to_numpy()))),
                       include_groups=False).reset_index())
            dec["gap"] = dec.p - dec.y
            dec.to_csv(f"{OUT}/test_decile.csv", index=False)

            pd.DataFrame(dict(
                k_CYC=d.k_CYC[te].astype(str), k_CNT=d.k_CNT[te].astype(str),
                k_CNTSCHID=d.k_CNTSCHID[te], k_CNTSTUID=d.k_CNTSTUID[te],
                k_w=d.k_w[te], y_scie=d.y_scie[te], y_scie_z=y[te],
                s_ESCS=d.s_ESCS[te], pred=p[te])).to_parquet(
                f"{OUT}/test_pred.parquet", index=False)

            # 数据集本体 + 段标签
            full = d.drop(columns=["gid"]).copy()
            full["split"] = sp.to_numpy()
            full.to_parquet(f"{POOL}/lowescs_split.parquet", index=False)

    tests = [sweep[s]["test"]["r2"] for s in sweep]
    vals = [sweep[s]["val"]["r2"] for s in sweep]
    summ = dict(n_rows=int(len(d)), n_school=int(d.gid.nunique()),
                cols=len(cols), cols_matrix=int(len(cols) * 2),
                config=dict(rounds=args.rounds, lr=args.lr, depth=args.depth),
                sweep=sweep,
                test_r2_mean=float(np.mean(tests)), test_r2_sd=float(np.std(tests)),
                val_r2_mean=float(np.mean(vals)),
                sec_total=round(sum(v.get("sec", 0) for v in sweep.values()), 1))
    json.dump(summ, open(f"{OUT}/results.json", "w"), ensure_ascii=False, indent=1)
    print(f"\n测试段 R2 五种子：均值 {np.mean(tests):.4f}  sd {np.std(tests):.4f}  "
          f"范围 {min(tests):.4f}-{max(tests):.4f}", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
