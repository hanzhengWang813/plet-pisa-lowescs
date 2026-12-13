import os
"""给低 ESCS 数据集补校内均值特征：同一 (周期, 学校) 内学生构念的均值，以及学校规模。
只用特征、不涉及任何成绩信息，因此不构成泄漏；测试校的均值由其本校学生算出。"""
import numpy as np, pandas as pd

POOL = os.environ.get("PISA_POOL", os.path.abspath("data/work/pool"))
d = pd.read_parquet(f"{POOL}/lowescs_split.parquet")
cols = [c for c in d.columns if (c.startswith("s_") or c.startswith("c_")) and d[c].notna().any()]
key = [d.k_CYC.astype("int32"), d.k_CNTSCHID.fillna(-1).astype("int64")]
g = d.groupby(key, observed=True)
sm = g[cols].transform("mean")
sm.columns = ["sm_" + c for c in cols]
n = g.size().rename("sm_n").reset_index()
d2 = pd.concat([d, sm.reset_index(drop=True)], axis=1)
d2 = d2.merge(n, on=["k_CYC", "k_CNTSCHID"], how="left") if False else d2
cnt = d.groupby(key, observed=True).size().reset_index(name="sm_n")
cnt.columns = ["k_CYC", "k_CNTSCHID", "sm_n"]
d2["k_CYC_i"] = d.k_CYC.astype("int32"); d2["sch_i"] = d.k_CNTSCHID.fillna(-1).astype("int64")
d2 = d2.merge(cnt, left_on=["k_CYC_i", "sch_i"], right_on=["k_CYC", "k_CNTSCHID"],
              how="left", suffixes=("", "_y"))
d2 = d2.drop(columns=[c for c in ["k_CYC_i", "sch_i", "sm_n_y"] if c in d2.columns])
d2["sm_logn"] = np.log1p(d2.sm_n)
print("added", len(cols), "school-mean cols; shape", d2.shape)
print("sm_n missing", int(d2.sm_n.isna().sum()))
d2.to_parquet(f"{POOL}/lowescs_split_sm.parquet", index=False)
print("saved")
