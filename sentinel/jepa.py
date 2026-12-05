"""Flow-JEPA: a self-supervised encoder for flow windows (Joint-Embedding Predictive Architecture).

Input: a window of the last K polls of one flow (see sentinel/flow_seq.py).
Training needs no labels. A context encoder sees a partly hidden window: some polls are removed
and some features of the remaining polls are blanked. A predictor must then predict, in embedding
space, what a target encoder outputs for the full window. The target encoder is an exponential
moving average (EMA) of the context encoder, so the targets drift slowly and the model cannot
cheat by collapsing everything to one point.

Why predict embeddings and not raw counters: raw counters are dominated by noise (iperf3 jitter,
poll timing). Predicting embeddings lets the model ignore what is not predictable and keep what
describes the flow's behaviour, which is what a classifier needs.

Uses after pretraining:
  * embed():         fixed-size vectors for a small classifier (sentinel/train_jepa.py)
  * anomaly_score(): how badly the predictor does on a window. Traffic unlike anything seen in
                     pretraining is hard to predict, which flags unseen attack types
                     (sentinel/jepa_zero_day.py).
"""
import copy
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .flow_seq import K, N_STEP_FEATURES, STEP_FEATURES

# Fixed feature groups blanked when scoring anomalies (indices into STEP_FEATURES).
_GROUPS = {
    "packet_rate": ["pkt_rate", "step_pkt_rate"],
    "byte_rate_and_size": ["byte_rate", "step_byte_rate", "avg_pkt_size"],
    "counters": ["pkts", "bytes"],
    "duration": ["duration"],
}
SCORE_GROUPS = [[STEP_FEATURES.index(f) for f in g] for g in _GROUPS.values()]


class Encoder(nn.Module):
    def __init__(self, d=64, layers=2, heads=4, k=K):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(2 * N_STEP_FEATURES, d), nn.GELU(), nn.Linear(d, d))
        self.pos = nn.Parameter(torch.randn(1, k, d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.tf = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)

    def forward(self, x, feat_hidden, visible):
        """x (B,K,F) normalised features, feat_hidden (B,K,F) 1 where a feature is blanked,
        visible (B,K) polls the encoder may look at (every row needs at least one)."""
        h = self.inp(torch.cat([x * (1 - feat_hidden), feat_hidden], -1)) + self.pos
        return self.norm(self.tf(h, src_key_padding_mask=~visible))


class Predictor(nn.Module):
    def __init__(self, d=64, layers=2, heads=4, k=K):
        super().__init__()
        self.mask_token = nn.Parameter(torch.zeros(1, 1, d))
        self.pos = nn.Parameter(torch.randn(1, k, d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.tf = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.out = nn.Linear(d, d)

    def forward(self, ctx, visible, targets):
        h = torch.where(visible[..., None], ctx, self.mask_token.expand_as(ctx)) + self.pos
        return self.out(self.tf(h, src_key_padding_mask=~(visible | targets)))


class FlowJEPA:
    def __init__(self, d=64, layers=2, heads=4, seed=0):
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.cfg = dict(d=d, layers=layers, heads=heads)
        self.encoder = Encoder(d, layers, heads)
        self.target = copy.deepcopy(self.encoder).requires_grad_(False)
        self.predictor = Predictor(d, layers, heads)
        self.mu = np.zeros(N_STEP_FEATURES, np.float32)
        self.sd = np.ones(N_STEP_FEATURES, np.float32)
        self.history = []

    # ------------------------------------------------------------------ helpers
    def _norm(self, X, M):
        Z = (X - self.mu) / self.sd
        Z[~M] = 0.0
        return torch.from_numpy(Z.astype(np.float32)), torch.from_numpy(M)

    def _random_masks(self, M, p_hide_poll=0.4, p_hide_feat=0.3):
        """Context = some polls hidden + some features blanked. Every row keeps >= 1 visible poll."""
        B, k = M.shape
        hide_poll = (torch.rand(B, k) < p_hide_poll) & M
        visible = M & ~hide_poll
        none_left = ~visible.any(1)
        if none_left.any():                                    # re-show the newest valid poll
            newest = (M.float() * torch.arange(1, k + 1)).argmax(1)
            visible[none_left, newest[none_left]] = True
        feat = (torch.rand(B, k, N_STEP_FEATURES) < p_hide_feat).float()
        all_hidden = feat.sum(-1, keepdim=True) == N_STEP_FEATURES
        feat = torch.where(all_hidden, torch.zeros_like(feat), feat)
        feat = feat * visible[..., None]
        # targets: every valid poll that the context does not fully see
        targets = M & (~visible | (feat.sum(-1) > 0))
        return visible, feat, targets

    @staticmethod
    def _pred_error(pred, tgt, targets):
        err = F.smooth_l1_loss(pred, tgt, reduction="none").mean(-1)     # (B,K)
        return (err * targets).sum(1) / targets.sum(1).clamp(min=1)

    # ------------------------------------------------------------------ training
    def fit(self, X, M, epochs=20, batch=512, lr=1e-3, ema=(0.99, 1.0), var_weight=1.0, cov_weight=0.04,
            verbose=True):
        valid = X[M]
        self.mu, self.sd = valid.mean(0), valid.std(0) + 1e-6
        Xt, Mt = self._norm(X, M)
        params = list(self.encoder.parameters()) + list(self.predictor.parameters())
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.05)
        n = len(Xt)
        steps_total, step = epochs * math.ceil(n / batch), 0
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps_total, pct_start=0.1)
        for ep in range(epochs):
            t0, tot, cnt = time.time(), 0.0, 0
            for idx in torch.randperm(n).split(batch):
                x, m = Xt[idx], Mt[idx]
                visible, feat, targets = self._random_masks(m)
                with torch.no_grad():
                    tgt = F.layer_norm(self.target(x, torch.zeros_like(feat), m), (self.cfg["d"],))
                ctx = self.encoder(x, feat, visible)
                pred = self.predictor(ctx, visible, targets)
                loss = self._pred_error(pred, tgt, targets).mean()
                # Variance + covariance terms (as in VICReg): without them the embeddings drift into a
                # handful of directions (dimensional collapse), which weakens distance-based scores.
                pooled = (ctx * visible[..., None]).sum(1) / visible.sum(1, keepdim=True)
                pooled = pooled - pooled.mean(0)
                std = torch.sqrt(pooled.var(0) + 1e-4)
                cov = (pooled.T @ pooled) / (len(pooled) - 1)
                off = cov - torch.diag(torch.diag(cov))
                loss = loss + var_weight * F.relu(1 - std).mean() + cov_weight * off.pow(2).sum() / self.cfg["d"]
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(params, 1.0)
                opt.step(); sched.step()
                mom = ema[1] - (ema[1] - ema[0]) * (math.cos(math.pi * step / steps_total) + 1) / 2
                with torch.no_grad():
                    for pt, pc in zip(self.target.parameters(), self.encoder.parameters()):
                        pt.mul_(mom).add_(pc.detach(), alpha=1 - mom)
                step += 1
                tot += loss.item() * len(idx); cnt += len(idx)
            self.history.append(tot / cnt)
            if verbose:
                print(f"  epoch {ep + 1:2d}/{epochs}  loss {tot / cnt:.4f}  ({time.time() - t0:.1f}s)")
        return self

    # ------------------------------------------------------------------ inference
    @torch.no_grad()
    def embed(self, X, M, batch=4096):
        """Mean over observed polls + newest poll, from the (EMA) target encoder: (n, 2d)."""
        self.target.eval()
        Xt, Mt = self._norm(X, M)
        out = []
        for i in range(0, len(Xt), batch):
            x, m = Xt[i:i + batch], Mt[i:i + batch]
            h = self.target(x, torch.zeros_like(x), m)
            mean = (h * m[..., None]).sum(1) / m.sum(1, keepdim=True).clamp(min=1)
            out.append(torch.cat([mean, h[:, -1]], -1))
        return torch.cat(out).numpy()

    @torch.no_grad()
    def anomaly_score(self, X, M, batch=4096):
        """Average prediction error over a fixed set of masks: blank each feature group in every
        poll, and hide each poll in turn (windows with >= 2 polls). Higher = less familiar."""
        self.encoder.eval(); self.predictor.eval(); self.target.eval()
        Xt, Mt = self._norm(X, M)
        scores = []
        for i in range(0, len(Xt), batch):
            x, m = Xt[i:i + batch], Mt[i:i + batch]
            tgt = F.layer_norm(self.target(x, torch.zeros_like(x), m), (self.cfg["d"],))
            errs, used = [], []
            for g in SCORE_GROUPS:                              # cross-feature prediction
                feat = torch.zeros_like(x); feat[..., g] = 1.0
                feat = feat * m[..., None]
                pred = self.predictor(self.encoder(x, feat, m), m, m)
                errs.append(self._pred_error(pred, tgt, m)); used.append(torch.ones(len(x)))
            for j in range(K):                                  # temporal prediction
                hide = torch.zeros_like(m); hide[:, j] = True
                targets = m & hide
                visible = m & ~hide
                ok = targets.any(1) & visible.any(1)
                visible = torch.where(ok[:, None], visible, m)  # rows that cannot use this mask
                pred = self.predictor(self.encoder(x, torch.zeros_like(x), visible), visible, targets)
                errs.append(self._pred_error(pred, tgt, targets) * ok); used.append(ok.float())
            scores.append(torch.stack(errs).sum(0) / torch.stack(used).sum(0))
        return torch.cat(scores).numpy()

    # ------------------------------------------------------------------ persistence
    def save(self, path, **extra):
        torch.save({"cfg": self.cfg, "mu": self.mu, "sd": self.sd, "history": self.history,
                    "encoder": self.encoder.state_dict(), "target": self.target.state_dict(),
                    "predictor": self.predictor.state_dict(), **extra}, path)

    @classmethod
    def load(cls, path):
        ck = torch.load(path, weights_only=False)
        m = cls(**ck["cfg"])
        m.encoder.load_state_dict(ck["encoder"]); m.target.load_state_dict(ck["target"])
        m.predictor.load_state_dict(ck["predictor"])
        m.mu, m.sd, m.history = ck["mu"], ck["sd"], ck["history"]
        return m
