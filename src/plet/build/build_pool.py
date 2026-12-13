#!/usr/bin/env python
"""构建四周期「学生 + 学校」合并数据集（不含教师）。

输入  data/dict_harmonize.csv  变量对齐字典（可用 PISA_DICT 覆盖）
      PISA 四周期 STU / SCH 主文件
输出  work/pool/L1_{cy}.parquet  单周期
      work/pool/pisa_L1.parquet  四周期纵向池化
      work/pool/build_report.json 质检

规则
 1. 主键 (CYC, CNT, CNTSTUID)；学校键 (CYC, CNT, CNTSCHID)，一校一行，左连接
 2. 列名统一为 s_{构念} / c_{构念}，不保留原始变量名
 3. 每个构念配 m_ 缺失指示（int8）；该周期整体未施测时整列为 NaN 且指示恒 1
 4. 目标 y_scie = 10 个科学 PV 的均值；y_scie_z 在 (CYC×CNT) 内标准化
 5. 连续预测变量保持原值，z 化留到建模时按 (CYC×CNT) 分组进行，避免重复落盘
"""
import os, re, json, numpy as np, pandas as pd, pyreadstat, warnings
warnings.filterwarnings("ignore")

ROOT = os.environ.get("PISA_ROOT", os.path.abspath("data/raw"))
WORK = os.environ.get("PISA_WORK", os.path.abspath("data/work"))
OUT = f"{WORK}/pool"
os.makedirs(OUT, exist_ok=True)
CYC = ["2015", "2018", "2022", "2025"]
F = {
    "2015": dict(STU=f"{ROOT}/2015/CY6_MS_CMB_STU_QQQ.sav", SCH=f"{ROOT}/2015/CY6_MS_CMB_SCH_QQQ.sav"),
    "2018": dict(STU=f"{ROOT}/2018/STU/CY07_MSU_STU_QQQ.sav", SCH=f"{ROOT}/2018/SCH/CY07_MSU_SCH_QQQ.sav"),
    "2022": dict(STU=f"{ROOT}/2022/CY08MSP_STU_QQQ.SAV", SCH=f"{ROOT}/2022/CY08MSP_SCH_QQQ.SAV"),
    "2025": dict(STU=f"{ROOT}/2025/CY09_MS_STU_PUF.sav", SCH=f"{ROOT}/2025/CY09_MS_SCH_PUF.sav"),
}
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
DICT_PATH = os.environ.get("PISA_DICT", os.path.join(REPO, "data", "dict_harmonize.csv"))
if not os.path.exists(DICT_PATH):            # fall back to the legacy location
    DICT_PATH = f"{WORK}/dict_harmonize.csv"
DICT = pd.read_csv(DICT_PATH)
rep = {"rows": {}, "match": {}, "cov": {}, "keydup": {}, "note": {}}


def cols_of(p):
    _, m = pyreadstat.read_sav(p, metadataonly=True, encoding="latin1")
    return list(m.column_names)


def norm_id(s):
    """统一标识符为字符串：数值型去小数，字符型去空白。"""
    if pd.api.types.is_numeric_dtype(s):
        return s.round().astype("Int64").astype("string")
    return s.astype("string").str.strip()


def enc_priv(s):
    """PRIVATESCH 编码跨期不一致：2018/2022 为 'public'/'private'，2025 为 1/2。"""
    if pd.api.types.is_numeric_dtype(s):
        return s.map({1.0: 0.0, 2.0: 1.0}).astype("float32")
    x = s.astype("string").str.strip().str.lower()
    return x.map({"public": 0.0, "private": 1.0}).astype("float32")


def zgroup(df, col, keys):
    g = df.groupby(keys, observed=True)[col]
    mu = g.transform("mean")
    sd = g.transform("std").replace(0, np.nan)
    return ((df[col] - mu) / sd).astype("float32")


parts = []
for cy in CYC:
    print(f"\n===== {cy}", flush=True)
    stu_map, sch_map = {}, {}
    for _, r in DICT.iterrows():
        v = r.get(f"v{cy}")
        if not isinstance(v, str) or not v:
            continue
        (stu_map if r.table == "STU" else sch_map)[f"{'s' if r.table=='STU' else 'c'}_{r.construct}"] = v

    # ---------- 学生 ----------
    sc = cols_of(F[cy]["STU"])
    pv = sorted([c for c in sc if re.fullmatch(r"PV\d+SCIE", c)], key=lambda x: int(re.findall(r"\d+", x)[0]))
    keys = [c for c in ["CNT", "CNTSTUID", "CNTSCHID", "STRATUM", "OECD", "W_FSTUWT"] if c in sc]
    stu_use = keys + pv + [v for v in stu_map.values() if v in sc]
    miss_stu = [f"s_{k}" for k, v in stu_map.items() if v not in sc]
    d, _ = pyreadstat.read_sav(F[cy]["STU"], usecols=stu_use, encoding="latin1")
    n0 = len(d)
    d = d.rename(columns={v: k for k, v in stu_map.items() if v in sc})
    for k in miss_stu:
        d[k] = np.nan
    print(f"  STU 原始 {n0:,} 行，取 {len(stu_use)} 列，缺失构念 {len(miss_stu)}")

    # ---------- 学校 ----------
    cc = cols_of(F[cy]["SCH"])
    sch_use = [c for c in ["CNT", "CNTSCHID"] if c in cc] + [v for v in sch_map.values() if v in cc]
    miss_sch = [f"c_{k}" for k, v in sch_map.items() if v not in cc]
    s, _ = pyreadstat.read_sav(F[cy]["SCH"], usecols=sch_use, encoding="latin1")
    s = s.rename(columns={v: k for k, v in sch_map.items() if v in cc})
    for k in miss_sch:
        s[k] = np.nan
    s = s.drop_duplicates(subset=["CNT", "CNTSCHID"])
    if "c_PRIVATESCH" in s.columns:
        s["c_PRIVATESCH"] = enc_priv(s["c_PRIVATESCH"])
    print(f"  SCH {len(s):,} 校，取 {len(sch_use)} 列")

    # ---------- 键统一 ----------
    d["CNT"] = d["CNT"].astype(str).str.strip()
    s["CNT"] = s["CNT"].astype(str).str.strip()
    for x in (d, s):
        x["CNTSCHID"] = x["CNTSCHID"].round().astype("Int64")

    # ---------- 左连接 ----------
    n_before = len(d)
    d = d.merge(s, on=["CNT", "CNTSCHID"], how="left", validate="m:1", indicator="_sch")
    d["m_sch"] = (d.pop("_sch") != "both").astype("int8")
    match = float(1 - d.m_sch.mean())
    if match < 0.9:  # 键类型不一致时退回字符串匹配
        print(f"  数值键匹配率仅 {match:.3f}，改用字符串键重试")
        d = d.drop(columns=[c for c in d.columns if c.startswith("c_")])
        d["_sid"] = norm_id(d["CNTSCHID"])
        s["_sid"] = norm_id(s["CNTSCHID"])
        d = d.merge(s.drop(columns=["CNTSCHID"]), on=["CNT", "_sid"], how="left",
                    validate="m:1", indicator="_sch")
        d["m_sch"] = (d.pop("_sch") != "both").astype("int8")
        match = float(1 - d.m_sch.mean())
        d = d.drop(columns=["_sid"])
    print(f"  学校匹配率 {match:.4f}  行数 {len(d):,}（连接前 {n_before:,}）")

    # ---------- 目标与键 ----------
    d["y_scie"] = d[pv].mean(axis=1, skipna=True).astype("float32")
    d = d.rename(columns={c: "y_" + c for c in pv})
    d["k_CYC"] = int(cy)
    d = d.rename(columns={"CNT": "k_CNT", "CNTSCHID": "k_CNTSCHID", "CNTSTUID": "k_CNTSTUID",
                          "STRATUM": "k_STRATUM", "OECD": "k_OECD", "W_FSTUWT": "k_w"})
    d["k_CNTSTUID"] = norm_id(d["k_CNTSTUID"])
    for c in ["k_w", "k_OECD"]:
        if c in d: d[c] = d[c].astype("float32")
    d["y_scie_z"] = zgroup(d, "y_scie", ["k_CYC", "k_CNT"])

    # ---------- 有效样本 ----------
    valid = d["k_w"].notna() & (d["k_w"] > 0)
    drop_w = int((~valid).sum())
    d = d[valid].reset_index(drop=True)
    print(f"  权重有效 {len(d):,}（剔除 {drop_w:,}）  y_scie 缺失 {d.y_scie.isna().mean():.4f}")

    # ---------- 缺失指示 ----------
    pred = [c for c in d.columns if c.startswith(("s_", "c_"))]
    nonnum = [c for c in pred if not pd.api.types.is_numeric_dtype(d[c])]
    if nonnum:
        print(f"  非数值构念列（转 NaN）: {nonnum}")
        for c in nonnum:
            d[c] = pd.to_numeric(d[c], errors="coerce")
    for c in pred:
        d["m_" + c] = d[c].isna().astype("int8")
        d[c] = d[c].astype("float32")

    dup = int(d.duplicated(["k_CYC", "k_CNT", "k_CNTSTUID"]).sum())
    rep["keydup"][cy] = dup
    rep["rows"][cy] = int(len(d))
    rep["match"][cy] = match
    rep["cov"][cy] = {c: float(d[c].notna().mean()) for c in pred}

    order = ["k_CYC", "k_CNT", "k_CNTSCHID", "k_CNTSTUID", "k_STRATUM", "k_OECD", "k_w",
             "y_scie", "y_scie_z"] + sorted([c for c in d.columns if c.startswith("y_PV")])
    order += pred + ["m_" + c for c in pred] + ["m_sch"]
    d["k_CNT"] = d["k_CNT"].astype("string")
    d = d[order]
    d.to_parquet(f"{OUT}/L1_{cy}.parquet", index=False)
    print(f"  -> L1_{cy}.parquet  {d.shape[0]:,} × {d.shape[1]}  键重复 {dup}")
    parts.append(d)

# ---------- 池化 ----------
P = pd.concat(parts, ignore_index=True)
P["k_CYC"] = P["k_CYC"].astype("int16")
P["k_CNT"] = P["k_CNT"].astype("category")
P.to_parquet(f"{OUT}/pisa_L1.parquet", index=False)
print(f"\n池化 {P.shape[0]:,} × {P.shape[1]} -> pisa_L1.parquet")

rep["total"] = int(len(P))
rep["total_by_cyc"] = {str(k): int(v) for k, v in P.k_CYC.value_counts().sort_index().items()}
rep["countries_by_cyc"] = {cy: int(P[P.k_CYC == int(cy)].k_CNT.nunique()) for cy in CYC}
rep["y_missing_by_cyc"] = {cy: float(P[P.k_CYC == int(cy)].y_scie.isna().mean()) for cy in CYC}
rep["n_predictors"] = int(len([c for c in P.columns if c.startswith(("s_", "c_"))]))
json.dump(rep, open(f"{OUT}/build_report.json", "w"), ensure_ascii=False, indent=1)
print("done")
