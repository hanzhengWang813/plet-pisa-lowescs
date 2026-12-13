#!/usr/bin/env python
"""从 2015/2018/2022/2025 分别提取低 ESCS 学生。

四层决定
 1. 尺子   : 用 ESCS 指数原值。四周期均为单指数（无 ESCS 复制值），故不涉及 Rubin 合并。
 2. 参照组 : 国家/体系内部（CNT），不用国际统一切点。
             依据：体系均值极差 -2.25(KHM)~0.70(ARE)，国间 SD 0.53-0.62，约为国内的 50%；
             且 ESCS 在 2015 重定标、2018 起 HISEI 改 ISCO-08，绝对值跨期不可直接比。
 3. 切点   : 国家内加权第 25 百分位（权重 W_FSTUWT），low = ESCS <= q25。
 4. 样本   : 保留 W_FSTUWT>0 且 ESCS 非缺失者；同时给出 4 种切法的敏感性计数。

产出
  work/lowescs_{cy}.parquet   全部有效学生 + 4 个标记
  work/lowescs_country.csv    每周期每体系：n、ESCS 均值/SD、切点、低 ESCS 占比
  work/lowescs_summary.json   总表
"""
import os, re, json, numpy as np, pandas as pd, pyreadstat, warnings
warnings.filterwarnings("ignore")
ROOT=os.environ.get("PISA_ROOT", os.path.abspath("data/raw")); WORK=os.environ.get("PISA_WORK", os.path.abspath("data/work"))
F={"2015":ROOT+"/2015/CY6_MS_CMB_STU_QQQ.sav",
   "2018":ROOT+"/2018/STU/CY07_MSU_STU_QQQ.sav",
   "2022":ROOT+"/2022/CY08MSP_STU_QQQ.SAV",
   "2025":ROOT+"/2025/CY09_MS_STU_PUF.sav"}

def wquant(x, w, qs):
    """加权分位（累积权重插值）。"""
    o=np.argsort(x, kind="stable"); x=np.asarray(x,float)[o]; w=np.asarray(w,float)[o]
    c=np.cumsum(w)
    if c[-1]<=0: return np.full(len(qs), np.nan)
    c=c/c[-1]
    return np.interp(qs, c, x)

rows=[]; summ={}
for cy, f in F.items():
    print("\n"+"="*72); print(f"### {cy}")
    _,m=pyreadstat.read_sav(f, metadataonly=True, encoding="latin1")
    cols=set(m.column_names)
    sc=[c for c in cols if re.fullmatch(r"PV\d+SCIE",c)]
    base=[c for c in ["CNT","CNTSTUID","CNTSCHID","STRATUM","OECD","ESCS","W_FSTUWT"] if c in cols]
    use=base+sorted(sc)
    d,_=pyreadstat.read_sav(f, usecols=use, encoding="latin1")
    n0=len(d)
    d=d[d.W_FSTUWT.notna()&(d.W_FSTUWT>0)&d.ESCS.notna()].copy()
    d["pv_sci"]=d[sorted(sc)].mean(axis=1) if sc else np.nan
    d=d.drop(columns=sorted(sc))
    n1=len(d)
    print(f"  原始 {n0:,} → 权重>0 且 ESCS 非缺失 {n1:,}（保留 {n1/n0:.4f}，剔除 {n0-n1:,}）")

    # 国家内加权切点
    q25=np.full(n1,np.nan); q20=np.full(n1,np.nan)
    crows=[]
    for cnt, g in d.groupby("CNT", sort=False):
        i=g.index.to_numpy(); idx=d.index.get_indexer(i)
        x=g.ESCS.to_numpy(float); w=g.W_FSTUWT.to_numpy(float)
        c25=float(wquant(x,w,[0.25])[0]); c20=float(wquant(x,w,[0.20])[0])
        q25[idx]=c25; q20[idx]=c20
        lo=(x<=c25)
        crows.append(dict(cyc=cy,CNT=cnt,n=len(g),
            escs_mean=float(np.average(x,weights=w)),
            escs_sd=float(np.sqrt(np.average((x-np.average(x,weights=w))**2,weights=w))),
            cut25=c25, cut25_unw=float(np.quantile(x,0.25)),
            low_n=int(lo.sum()), low_share_unw=float(lo.mean()),
            low_wshare=float(w[lo].sum()/w.sum())))
    d["cut25"]=q25; d["cut20"]=q20
    d["low25"]=(d.ESCS<=d.cut25).astype(np.int8)          # 主定义
    d["low20"]=(d.ESCS<=d.cut20).astype(np.int8)          # 敏感性 1
    d["low_neg"]=(d.ESCS<0).astype(np.int8)               # 敏感性 2：OECD 均值以下
    d["low_intl"]=(d.ESCS<=-0.6745).astype(np.int8)       # 敏感性 3：国际统一切点

    s=d
    summ[cy]=dict(n_raw=int(n0), n_valid=int(n1),
        low25=int(s.low25.sum()), low25_wshare=float(s.W_FSTUWT[s.low25==1].sum()/s.W_FSTUWT.sum()),
        low20=int(s.low20.sum()), low_neg=int(s.low_neg.sum()), low_intl=int(s.low_intl.sum()),
        n_country=int(s.CNT.nunique()),
        escs_mean=float(np.average(s.ESCS,weights=s.W_FSTUWT)),
        cut25_median=float(np.median(d.cut25)))
    print(f"  低 ESCS（国家内加权 P25）{summ[cy]['low25']:,} 人，"
          f"加权占比 {summ[cy]['low25_wshare']:.4f}，体系 {summ[cy]['n_country']} 个")
    print(f"  敏感性：P20 {summ[cy]['low20']:,} | ESCS<0 {summ[cy]['low_neg']:,} | "
          f"国际切点≤-0.6745 {summ[cy]['low_intl']:,}")
    d.to_parquet(f"{WORK}/lowescs_{cy}.parquet", index=False)
    rows+=crows
    del d

pd.DataFrame(rows).to_csv(f"{WORK}/lowescs_country.csv", index=False)
json.dump(summ, open(f"{WORK}/lowescs_summary.json","w"), ensure_ascii=False, indent=1)

print("\n"+"="*72)
t=pd.DataFrame(summ).T
print(t.to_string())
tot=sum(v["low25"] for v in summ.values())
print(f"\n四周期合计低 ESCS：{tot:,} 人")
print("已存 work/lowescs_{cy}.parquet / lowescs_country.csv / lowescs_summary.json")
