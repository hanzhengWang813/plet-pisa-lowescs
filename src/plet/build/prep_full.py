import os
#!/usr/bin/env python
"""构建全量预训练集（严格排除低 ESCS 验证校与测试校）。

协议
----
1. 校准集固定为**低 ESCS 训练段**：档位边界、离散词表、体系嵌入索引全部由它拟合，
   预训练与微调共用，保证同一 token id 在两阶段指向同一取值区间。
2. 排除以**学校**为单位：低 ESCS 的划分按校进行，若只排除低 ESCS 学生本人，
   同校的非低 ESCS 学生仍会把该校信息（尤其 sm_ 校内均值）带进预训练。
3. sm_ 特征是"本校低 ESCS 学生的均值"，按 (周期, 学校) 映射给全量所有学生；
   完全没有低 ESCS 学生的学校取缺失，走缺失槽。
4. 预训练集内部再按校切 10% 作早停用（preval），与 pre 无学校重叠。

产物 work/pool/full_pre.npz
  X uint8 (n, 163)  id 矩阵，[学生 81 | 校内均值 82]
  lab int8          是否达到 410
  y float32         y_scie 原始分
  w float32         学生权重
  sp int8           0=pre 1=preval
  cyc uint8, uid int32
  以及 cards / offs / vocab 等元数据
"""
import json
import sys
import numpy as np, pandas as pd
import enc as ENC

POOL = os.environ.get("PISA_POOL", os.path.abspath("data/work/pool"))
CYC = ["2015", "2018", "2022", "2025"]
CUT = 410.0

# --leak：不排除任何学校，低 ESCS 验证校与测试校的学生也进入训练集。
# 这是**带泄漏的上界口径**，只用来回答"数据量本身还有没有用"，
# 结果不能作为性能估计。产物写到 full_pre_leak.npz，与干净版分开。
LEAK = "--leak" in sys.argv
# --mid：只排除低 ESCS 验证/测试**学生本人**，同校的非低 ESCS 学生全部保留。
# 用来把"测试学生进了训练集"与"同校环境信息"这两件事分开。
MID = "--mid" in sys.argv
assert not (LEAK and MID), "--leak 与 --mid 互斥"


def sch_key(d):
    return d.k_CYC.astype("int32").astype(str) + "_" + \
           d.k_CNTSCHID.fillna(-1).astype("int64").astype(str)


print("== 读校准集（低 ESCS）")
L = pd.read_parquet(f"{POOL}/lowescs_split_sm.parquet")
L = L[L.y_scie_z.notna()].reset_index(drop=True)
L["sch"] = sch_key(L)
cols = [c for c in L.columns
        if (c.startswith("s_") or c.startswith("c_")) and L[c].notna().any()]
extra = ["sm_" + c for c in cols] + ["sm_logn"]
Xl = L[cols].to_numpy(np.float32).copy()
El = L[extra].to_numpy(np.float32).copy()
trl = (L.split == "train").to_numpy()

disc_s = ENC.disc_probe(Xl, trl, 12)
disc_e = ENC.disc_probe(El, trl, 12)
par_s = ENC.fit_ids(Xl, trl, disc_s, 12)
par_e = ENC.fit_ids(El, trl, disc_e, 12)
cards = ENC.apply_ids(Xl, par_s)[1] + ENC.apply_ids(El, par_e)[1]
offs = np.concatenate([[0], np.cumsum(cards)[:-1]]).astype(np.int64)
vocab = int(np.sum(cards))
print(f"  学生 {len(cols)} 列（离散 {int(disc_s.sum())}）/ 校内 {len(extra)} 列"
      f"（离散 {int(disc_e.sum())}）  词表 {vocab}  最大档 {max(cards)}")

ukeys = np.unique(L.k_CYC.astype(str) + "_" + L.k_CNT.astype(str))
print(f"  体系 {len(ukeys)} 个")

sm_map = (L[["sch"] + extra].drop_duplicates("sch").set_index("sch")[extra])
print(f"  校内均值映射 {len(sm_map):,} 校")

vate_sch = set(L.loc[L.split.isin(["val", "test"]), "sch"])
drop_sch = set()
if not (LEAK or MID):
    drop_sch = set(vate_sch)
    print(f"  低 ESCS val+test 校 {len(drop_sch):,}（整校排除）")
elif LEAK:
    print(f"  [泄漏口径] 不排除任何学校；低 ESCS val/test 校 "
          f"{len(vate_sch):,} 所全部进入训练集")
else:
    print(f"  [中间口径] 不按校排除；稍后只剔除低 ESCS val/test 学生本人")

print("\n== 读全量")
P = pd.read_parquet(f"{POOL}/pisa_L1.parquet")
P = P[P.y_scie_z.notna()].reset_index(drop=True)
n_all = len(P)
P["sch"] = sch_key(P)
print(f"  {n_all:,} 行  {P.sch.nunique():,} 校")
P = P[~P.sch.isin(drop_sch)].reset_index(drop=True)
print(f"  排除后 {len(P):,} 行（保留 {len(P)/n_all:.3f}）")

n_mid = 0
if MID:
    # 精确按 (周期, 学生 ID) 剔除低 ESCS 验证/测试学生本人，同校其他人全保留
    kb = L.loc[L.split.isin(["val", "test"]), ["k_CYC", "k_CNTSTUID"]].copy()
    kb["k_CYC"] = kb.k_CYC.astype(str)
    kb["k_CNTSTUID"] = kb.k_CNTSTUID.astype(str)
    kb["_d"] = 1
    kb = kb.drop_duplicates(["k_CYC", "k_CNTSTUID"])
    Pb = P[["k_CYC", "k_CNTSTUID"]].copy()
    Pb["k_CYC"] = Pb.k_CYC.astype(str)
    Pb["k_CNTSTUID"] = Pb.k_CNTSTUID.astype(str)
    Pb = Pb.merge(kb, on=["k_CYC", "k_CNTSTUID"], how="left")
    keep = Pb._d.isna().to_numpy()
    n_mid = int((~keep).sum())
    P = P[keep].reset_index(drop=True)
    print(f"  [中间口径] 剔除低 ESCS val/test 学生本人 {n_mid:,} 行 -> 剩 {len(P):,}")

Xf = P[cols].to_numpy(np.float32).copy()
Ef = np.full((len(P), len(extra)), np.nan, np.float32)
pos = pd.Index(sm_map.index).get_indexer(P.sch.to_numpy())
hit = pos >= 0
Ef[hit] = sm_map.to_numpy(np.float32)[pos[hit]]
print(f"  校内均值命中 {hit.mean():.4f}（未命中走缺失槽）")

print("\n== 编码")
Xraw = np.hstack([Xf, Ef]).astype(np.float32)   # 原始值，供 PLE 在线展开
Xid, c1 = ENC.apply_ids(Xf, par_s)
Eid, c2 = ENC.apply_ids(Ef, par_e)
assert c1 + c2 == cards, "编码卡片与校准不一致"
X = np.hstack([Xid, Eid]).astype(np.uint8)
del Xid, Eid, Xf, Ef

lab = (P.y_scie.to_numpy(np.float32) >= CUT).astype(np.int8)
y = P.y_scie.to_numpy(np.float32)
w = P.k_w.to_numpy(np.float32)
cyc = np.searchsorted(np.array(CYC), P.k_CYC.astype(str).to_numpy()).astype(np.uint8)
uid = np.searchsorted(ukeys, (P.k_CYC.astype(str) + "_" + P.k_CNT.astype(str)).to_numpy())
uid = uid.astype(np.int32)
assert uid.max() < len(ukeys), "出现校准集未见的体系"

sch = P.sch.to_numpy()
us = np.unique(sch)
rng = np.random.default_rng(7)
if LEAK or MID:
    # 早停段必须干净：只在"不含低 ESCS val/test 学生"的学校里抽，
    # 否则早停本身就在替测试段选 epoch，泄漏会被放大到无法解释。
    us_clean = np.array([u for u in us if u not in vate_sch])
    hold = set(rng.choice(us_clean, size=max(1, int(round(len(us_clean) * 0.10))),
                          replace=False))
    print(f"  早停留出只在干净校中抽：{len(us_clean):,} 校可选")
else:
    hold = set(rng.choice(us, size=max(1, int(round(len(us) * 0.10))), replace=False))
sp = np.isin(sch, list(hold)).astype(np.int8)
print(f"\n  预训练 {int((sp == 0).sum()):,} 行 / 早停 {int((sp == 1).sum()):,} 行"
      f"（{len(hold):,} 校留出）")
print(f"  达标率 pre {lab[sp == 0].mean():.4f}   preval {lab[sp == 1].mean():.4f}")

n_low_vate = int(P.sch.isin(set(L.loc[L.split.isin(["val", "test"]), "sch"])).sum())
_note = ("含低 ESCS 本人（泄漏）" if LEAK else
         ("已剔除本人，只剩同校非低 ESCS 学生" if MID else "应为 0"))
print(f"\n  其中属于低 ESCS val/test 校的行 {n_low_vate:,}"
      f"（{n_low_vate/len(P):.3f}，{_note}）")

SUF = "_leak" if LEAK else ("_mid" if MID else "")
np.savez(f"{POOL}/full_pre{SUF}.npz",
                    X=X, Xraw=Xraw, lab=lab, y=y, w=w, sp=sp, cyc=cyc, uid=uid,
                    cards=np.array(cards, np.int64), offs=offs, vocab=vocab,
                    nf=len(cols), extra_n=len(extra))
json.dump(dict(n=int(len(X)), nf=len(cols), extra_n=len(extra), vocab=vocab,
               max_card=int(max(cards)), n_ukeys=int(len(ukeys)),
               disc_student=[c for c, b in zip(cols, disc_s) if b],
               disc_sm=[c for c, b in zip(extra, disc_e) if b],
               drop_schools=int(len(drop_sch)), n_all=n_all, leak=bool(LEAK),
               mid=bool(MID), n_mid_dropped=int(n_mid),
               n_vate_rows=n_low_vate,
               pre_rate=float(lab[sp == 0].mean())),
          open(f"{POOL}/full_pre{SUF}_meta.json", "w"), ensure_ascii=False, indent=1)
print(f"\n-> {POOL}/full_pre{SUF}.npz  X{X.shape} {X.dtype} {X.nbytes/1e6:.0f}MB  "
      f"Xraw {Xraw.nbytes/1e6:.0f}MB")
