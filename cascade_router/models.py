"""Base model (backbone + head 0), WTA heads 1/2, and the router's match judge g_theta."""
import re

import torch
import torch.nn as nn


def parse_arch(arch):
    """'mlp_8x2' -> [8, 8]; 'linear' -> [] (Z is then the standardised input)."""
    if arch == "linear":
        return []
    m = re.fullmatch(r"mlp_(\d+)x(\d+)", arch)
    if not m:
        raise ValueError(f"unknown arch {arch!r}; expected 'linear' or 'mlp_<width>x<depth>'")
    return [int(m.group(1))] * int(m.group(2))


def _buf(v):
    return torch.as_tensor(v).detach().clone().float()


class BaseModel(nn.Module):
    """x -> standardise -> backbone f -> Z [N, d] -> head 0 -> standardised output -> days."""

    def __init__(self, in_dim, widths, x_mu, x_sd, y_mu, y_sd, dropout=0.0):
        super().__init__()
        layers, d = [], in_dim
        for w in widths:
            layers += [nn.Linear(d, w), nn.ReLU()] + ([nn.Dropout(dropout)] if dropout > 0 else [])
            d = w
        self.backbone = nn.Sequential(*layers)  # empty Sequential is the identity
        self.z_dim = d
        self.head0 = nn.Linear(d, 1)
        self.register_buffer("x_mu", _buf(x_mu))
        self.register_buffer("x_sd", _buf(x_sd))
        self.register_buffer("y_mu", _buf(y_mu))
        self.register_buffer("y_sd", _buf(y_sd))

    def embed(self, x):
        return self.backbone((x - self.x_mu) / self.x_sd)

    def to_days(self, out):
        return self.y_mu + self.y_sd * out.squeeze(-1)

    def forward(self, x):
        return self.to_days(self.head0(self.embed(x)))


class LinearHead(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.linear = nn.Linear(d, 1)

    def forward(self, z):
        return self.linear(z)


class MLPHead(nn.Module):
    """Linear skip (so copy_noise can copy head 0 into it) + an MLP residual whose last layer starts at 0."""

    def __init__(self, d, hidden):
        super().__init__()
        self.linear = nn.Linear(d, 1)
        self.mlp = nn.Sequential(nn.Linear(d, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, z):
        return self.linear(z) + self.mlp(z)


def make_head(arch, d, hidden):
    if arch == "linear":
        return LinearHead(d)
    if arch == "mlp":
        return MLPHead(d, hidden)
    raise ValueError(f"unknown head_arch {arch!r}")


class Cascade(nn.Module):
    """Frozen base + heads 1, 2. predict(x) -> Z [N, d], YHAT [N, 3] in days."""

    def __init__(self, base, heads):
        super().__init__()
        self.base = base
        self.heads = heads

    @torch.no_grad()
    def predict(self, x):
        z = self.base.embed(x)
        yh = [self.base.to_days(self.base.head0(z))] + [self.base.to_days(h(z)) for h in self.heads]
        return z, torch.stack(yh, 1)


class SwitchPolicy(nn.Module):
    """One match judge shared across matches: logit of P(switch to the challenger).

    state: what the judge knows about where it is in the tournament, besides who the champion is.
      "none"    nothing (original)
      "t"       match index t (1..n_steps)
      "t_prev"  t + the previous decision a_{t-1} (0 = no previous match, 1 = stayed, 2 = switched)

    state_fill: ablation of that state block (same shape, same network):
      "real"    the state embeddings
      "zeros"   all zeros
      "random"  fresh N(0, 1) noise on every call (embeddings are N(0, 1) at init, so the scale matches)
    """

    STATES = ("none", "t", "t_prev")
    FILLS = ("real", "zeros", "random")

    def __init__(self, ctx_dim, n_heads=3, emb_dim=8, hidden=64, n_steps=2, state="t_prev", state_fill="real"):
        super().__init__()
        if state not in self.STATES:
            raise ValueError(f"unknown router_state {state!r}; expected one of {self.STATES}")
        if state_fill not in self.FILLS:
            raise ValueError(f"unknown router_state_fill {state_fill!r}; expected one of {self.FILLS}")
        if state_fill != "real" and state == "none":
            raise ValueError("router_state_fill needs a state to replace; router_state is 'none'")
        self.state = state
        self.state_fill = state_fill
        self.id_emb = nn.Embedding(n_heads, emb_dim)
        extra = 0
        if state in ("t", "t_prev"):
            self.t_emb = nn.Embedding(n_steps, emb_dim)
            extra += emb_dim
        if state == "t_prev":
            self.prev_emb = nn.Embedding(3, emb_dim)
            extra += emb_dim
        self.net = nn.Sequential(nn.Linear(ctx_dim + 4 + 2 * emb_dim + extra, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        nn.init.zeros_(self.net[-1].bias)  # p starts near 0.5

    def forward(self, c, champ, chal, yhs, t, prev):
        """t: int, 1-based match index. prev: [N] long, a_{t-1} coded 0 none / 1 stayed / 2 switched."""
        yc = yhs.gather(1, champ[:, None])
        yx = yhs.gather(1, chal[:, None])
        f = [c, yc, yx, yx - yc, (yx - yc).abs(), self.id_emb(champ), self.id_emb(chal)]
        s = []
        if self.state in ("t", "t_prev"):
            s.append(self.t_emb(torch.full_like(champ, t - 1)))
        if self.state == "t_prev":
            s.append(self.prev_emb(prev))
        if s:
            s = torch.cat(s, 1)
            if self.state_fill == "zeros":
                s = torch.zeros_like(s)
            elif self.state_fill == "random":
                s = torch.randn_like(s)
            f.append(s)
        return self.net(torch.cat(f, 1)).squeeze(1)
