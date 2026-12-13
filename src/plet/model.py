"""PLET: Piecewise-Linear-Encoding Transformer.

The model is a Feature-Tokenizer Transformer whose numerical tokenizer is a
piecewise linear encoding (PLE) of each indicator: every indicator is cut at
quantiles of the training split into ``bins`` segments, a value is interpolated
between the two neighbouring cut-points, and a dedicated slot is reserved for
missing values. Each indicator therefore owns a ``bins + 2`` dimensional
one-hot/linspace vector, projected into a token by an indicator-specific matrix.

Only the PLET path is included here. The MLP / CNN / XGBoost baselines used for
comparison in the paper are deliberately not part of this package.
"""
import numpy as np
import torch
import torch.nn as nn


class FT(nn.Module):
    """Feature Tokenizer + Transformer。

    card=0：每个数值特征一个标量 token（值*w+b），缺失用可学习加性嵌入。
    card>0：每个数值特征先做分段线性编码成 card 维，再用该特征专属的
            (card, d) 投影成 token。这是 FT-Transformer 原文对数值特征的
            推荐处理，等价于把"硬阈值"写进 tokenizer。
    CLS token 后面可拼周期 token 与体系 token。
    """

    def __init__(self, nf, d=64, layers=3, heads=8, p=0.1,
                 n_cyc=0, n_uid=0, card=0, pool="cls", lin=0, x_dim=0, n_out=1,
                 d_tok=0, tok="", tok_n=0, tok_off=None, tok_std=0.02,
                 hyb_nc=0, hyb_W=0, hyb_nd=0, hyb_perm=None,
                 mup=0, mup_base=256, wid=0):
        super().__init__()
        self.nf = nf
        self.mup = int(mup)
        self.mup_base = int(mup_base)
        # m = 当前宽度 / base 宽度。μP 的全部缩放都写成 m 的函数，
        # 于是 m=1（base 宽度）时与 SP 只差初始化常数。
        self.mup_m = (float(d) / float(self.mup_base)) if self.mup else 1.0
        self.tok = str(tok)
        self.card = 0 if self.tok else card
        self.pool = pool
        # d_tok 把"特征 embedding 维度"从模型宽度里解耦出来：
        # token 先在 d_tok 维里表示，再线性投影进 d 维的编码器。
        self.d_tok = d_tok if ((card or self.tok) and d_tok) else d
        self.proj = (nn.Linear(self.d_tok, d, bias=False)
                     if self.d_tok != d else None)
        if self.proj is not None:
            # 默认的 kaiming_uniform 会让 d_tok 越大输出越小：d_tok=1024 时
            # token 的 sd 只有 0.004，压不过 femb（0.02），特征信息被身份向量盖住。
            # 按 Xavier 定标，使投影后的 token 与 femb 同量级。
            nn.init.xavier_uniform_(self.proj.weight)
        if self.tok == "hyb":
            # 混合：离散特征查词表（无插值），连续特征仍走 PLE 插值投影。
            # 对 s_FEMALE 这类二值变量，插值没有意义；对量表分，插值保留了
            # 档位之间的精细位置，丢掉可惜。两类各用各的表示。
            self.hnc, self.hW, self.hnd = int(hyb_nc), int(hyb_W), int(hyb_nd)
            self.wv = nn.Parameter(torch.randn(self.hnc, self.hW, self.d_tok)
                                   / np.sqrt(self.hW))
            self.emb = nn.Embedding(int(tok_n), self.d_tok)
            nn.init.normal_(self.emb.weight, std=tok_std)
            off = np.zeros(self.hnd, np.int64) if tok_off is None else np.asarray(tok_off, np.int64)
            self.register_buffer("toff", torch.from_numpy(off))
            pm = np.arange(nf, dtype=np.int64) if hyb_perm is None else np.asarray(hyb_perm, np.int64)
            self.register_buffer("tp", torch.from_numpy(pm))
        elif self.tok:
            # 词表式：每个 (特征, 档位) 是一个词，查表得到 d_tok 维词向量。
            # 初始化用 0.02（transformer 词向量惯例），不再用 1/sqrt(card)——
            # 后者让 token 范数达到 sqrt(d)，把 femb 的方向信息完全盖住。
            self.emb = nn.Embedding(int(tok_n), self.d_tok)
            nn.init.normal_(self.emb.weight, std=tok_std)
            off = np.zeros(nf, np.int64) if tok_off is None else np.asarray(tok_off, np.int64)
            self.register_buffer("toff", torch.from_numpy(off))
        elif card:
            self.wv = nn.Parameter(torch.randn(nf, card, self.d_tok) / np.sqrt(card))
        else:
            # 标量 token：v 是每列一个数。
            # wid=0 时 w 是 (nf,1)，广播后 token 在 d 个维度上取同一个值——这不是
            # token，是一个常数方向，特征之间只能靠 femb 区分，实测会掉到 0.68。
            # wid=1 时 w/b 都是 (nf,d)，逐维加权，才是 FT-Transformer 的原式
            # token_j = x_j·W_j + b_j（W_j ∈ R^d）。
            if wid:
                self.w = nn.Parameter(torch.randn(nf, d) / np.sqrt(3.0))
                self.b = nn.Parameter(torch.zeros(nf, d))
            else:
                self.w = nn.Parameter(torch.ones(nf, 1))
                self.b = nn.Parameter(torch.zeros(nf))
            self.memb = nn.Parameter(torch.randn(nf, d) * 0.02)
        self.femb = nn.Parameter(torch.randn(nf, d) * 0.02)
        self.tdrop = nn.Dropout(p)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.e_cyc = nn.Embedding(n_cyc, d) if n_cyc else None
        self.e_uid = nn.Embedding(n_uid, d) if n_uid else None
        layer = nn.TransformerEncoderLayer(d_model=d, nhead=heads, dim_feedforward=d * 4,
                                           dropout=p, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        hin = 2 * d if pool == "both" else d
        self.head = nn.Sequential(nn.Linear(hin, d), nn.GELU(), nn.Linear(d, n_out))
        # 线性旁路：注意力要先把"线性可解的部分"学出来才轮得到交互，代价很高。
        # 直接给一条 token 输入 -> 输出的线性短路，网络只需学习残差。
        self.lin = nn.Linear(x_dim, n_out) if lin else None
        self.grp = None
        self.fdrop = 0.0
        self.ng = 0
        if self.mup:
            self._init_mup()

    def _init_mup(self):
        """μP 初始化与逐层学习率倍率。

        隐藏层（attention 的 in_proj / out_proj、FFN 的 linear1 / linear2、
        head 的第一层）：var = 1/fan_in，lr × 1/m。
        readout（head 最后一层）：var = 1/base_width（与当前宽度无关），
        lr 不缩，前向输出除以 m。
        token 侧（wv / proj）属 read-in：var = 1/fan_in，lr × 1/m。
        embedding 表（emb / femb / cls / 周期 / 体系）与 LayerNorm 不缩。
        bias 跟随所属层的 lr 倍率，初始化清零。
        """
        m = float(self.mup_m)
        ro = self.head[-1] if isinstance(self.head, nn.Sequential) else None
        for mod in self.modules():
            if isinstance(mod, nn.MultiheadAttention):
                # MHA 把 qkv 拼成一个 (3d, d) 矩阵，它不是 nn.Linear，
                # 所以上面那轮遍历碰不到它，必须单独处理。
                nn.init.normal_(mod.in_proj_weight, std=1.0 / np.sqrt(mod.embed_dim))
                if mod.in_proj_bias is not None:
                    nn.init.zeros_(mod.in_proj_bias)
                continue
            if not isinstance(mod, nn.Linear) or mod.weight.dim() != 2:
                continue
            fan_in = mod.weight.shape[1]
            # readout 的方差取与宽度无关的常数 1/(3·base)：常数 3 来自 PyTorch
            # Linear 默认 kaiming_uniform(√5) 的 std=1/√(3·fan_in)，这样 m=1
            # 时与 SP 的 readout 初始化逐位相同。
            sd = ((1.0 / np.sqrt(3.0 * self.mup_base)) if mod is ro
                  else (1.0 / np.sqrt(fan_in)))
            nn.init.normal_(mod.weight, std=sd)
            if mod.bias is not None:
                nn.init.zeros_(mod.bias)
        for p in self.parameters():
            p._mup_lr_mult = 1.0
        if hasattr(self, "wv"):
            self.wv._mup_lr_mult = 1.0 / m
        if self.proj is not None:
            self.proj.weight._mup_lr_mult = 1.0 / m
        for n, p in self.named_parameters():
            if n.startswith("enc.") and p.dim() == 2:
                p._mup_lr_mult = 1.0 / m
            if n.startswith("head.0."):
                p._mup_lr_mult = 1.0 / m
        for p in ro.parameters():
            p._mup_lr_mult = 1.0

    def forward(self, x, cidx=None, uid=None):
        f = self.nf
        if self.tok == "hyb":
            nc, W = self.hnc, self.hW
            t_c = torch.einsum("ncd,bnc->bnd", self.wv,
                               x[:, :nc * W].view(-1, nc, W))
            ix = torch.clamp(x[:, nc * W:].long(), min=0) + self.toff.view(1, -1)
            t = torch.cat([t_c, self.emb(ix)], 1)[:, self.tp]
            if self.proj is not None:
                t = self.proj(t)
        elif self.tok:
            t = self.emb(torch.clamp(x.long(), min=0) + self.toff.view(1, -1))
            if self.proj is not None:
                t = self.proj(t)
        elif self.card:
            t = torch.einsum("ncd,bnc->bnd", self.wv, x.view(-1, f, self.card))
            if self.proj is not None:
                t = self.proj(t)
        else:
            v, mi = x[:, :f], x[:, f:]
            # wid=1 时 w/b 是 (nf,d)，unsqueeze(0) 后与 (b,f,d) 逐维相乘；
            # wid=0 时是 (nf,1)，同一份代码仍然成立。
            t = (v.unsqueeze(-1) * self.w.unsqueeze(0) + self.b.unsqueeze(0)
                 + mi.unsqueeze(-1) * self.memb.unsqueeze(0))
        t = self.tdrop(t + self.femb.unsqueeze(0))
        extra = [self.cls.expand(t.shape[0], -1, -1)]
        if self.e_cyc is not None:
            extra.append(self.e_cyc(cidx).unsqueeze(1))
        if self.e_uid is not None:
            extra.append(self.e_uid(uid).unsqueeze(1))
        t = self.enc(torch.cat(extra + [t], dim=1))
        # 池化只用特征 token，把周期/体系 token 排除在均值之外
        if self.pool == "cls":
            h = self.norm(t[:, 0])
        elif self.pool == "mean":
            h = self.norm(t[:, -f:].mean(1))
        else:
            h = torch.cat([self.norm(t[:, 0]), self.norm(t[:, -f:].mean(1))], -1)
        o = self.head(h)
        if self.mup:
            # readout 的前向倍率：logits 与宽度无关，否则宽度一大 softmax 就饱和
            o = o / self.mup_m
        o = o.squeeze(-1)
        return o + self.lin(x).squeeze(-1) if self.lin is not None else o




# ---------------------------------------------------------------- builders ---
DEFAULTS = dict(d_model=256, layers=6, heads=8, dropout=0.2, bins=12,
                n_cyc=4, n_uid=None, n_out=2, n_feat=163)


def build_plet(n_feat=163, n_cyc=4, n_uid=318, bins=12, d_model=256,
               layers=6, heads=8, dropout=0.2, n_out=2):
    """Instantiate the PLET used in the paper (d_model 256, 6 layers)."""
    card = bins + 2            # bins+1 value slots + 1 missing slot
    return FT(n_feat, d=d_model, layers=layers, heads=heads, p=dropout,
              card=card, pool="cls", lin=0, x_dim=n_feat * card,
              n_out=n_out, d_tok=0, tok="", wid=0, n_cyc=n_cyc, n_uid=n_uid)


def load_plet(weight_path, n_feat=163, n_cyc=4, bins=12, d_model=256,
              layers=6, heads=8, dropout=0.2, cfg=None, map_location="cpu"):
    """Load a trained PLET checkpoint and rebuild the matching module.

    ``e_uid`` (the education-system embedding) is sized from the checkpoint, so
    the caller does not need to know how many systems the model was trained on.
    """
    try:                                  # torch >= 2.0: refuse arbitrary pickles
        sd = torch.load(weight_path, map_location=map_location, weights_only=True)
    except TypeError:                     # older torch has no weights_only
        sd = torch.load(weight_path, map_location=map_location)
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    cfg = dict(cfg or {})
    d_model = int(cfg.get("d_model", d_model))
    layers = int(cfg.get("layers", layers))
    heads = int(cfg.get("heads", heads))
    dropout = float(cfg.get("dropout", dropout))
    bins = int(cfg.get("bins", bins))
    n_out = int(sd["head.2.weight"].shape[0])
    n_feat = int(sd["wv"].shape[0])
    n_uid = int(sd["e_uid.weight"].shape[0]) if "e_uid.weight" in sd else 0
    model = build_plet(n_feat=n_feat, n_cyc=n_cyc, n_uid=n_uid, bins=bins,
                       d_model=d_model, layers=layers, heads=heads,
                       dropout=dropout, n_out=n_out)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if missing or unexpected:
        raise RuntimeError(
            "checkpoint mismatch: missing=%s unexpected=%s"
            % (list(missing)[:5], list(unexpected)[:5]))
    model.eval()
    return model
