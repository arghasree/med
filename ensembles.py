#!/usr/bin/env python
"""
Sequentially grown last-layer delta_w ensemble.

Idea
----
Take a trained model, freeze it, and keep its last linear layer weights W (and
bias b) fixed.  Then grow an ensemble ONE MEMBER AT A TIME:

    member 1 : W_eff = W + delta_W_1,  trained on the samples the frozen base
               model gets wrong
    member 2 : W_eff = W + delta_W_2,  trained on the samples member 1 still
               gets wrong
    member k : W_eff = W + delta_W_k,  trained on the samples member k-1 still
               gets wrong

Only the deltas ever receive gradients.  Each member is early-stopped on a
stratified inner-validation split of its own pool, and each pool is strictly
smaller than the last, so the training set shrinks as the ensemble grows.

Regression models
-----------------
This repo's checkpoint (mlp_gestational_age.pt) is a REGRESSOR: Linear(512, 1),
linear output, MAE loss, predicting gestational age in days.  "Misclassified"
is therefore defined through the preterm decision boundary (default 259 days):
a sample is wrong when the predicted side of the threshold differs from the
true side.  Members are trained with the same L1 loss the base model used, and
scored by whether they move the sample back across the boundary.

Read this before trusting the output
------------------------------------
1. A member is scored on the pool it trained on, so "solved" is a fitting
   number, not a generalization number.  --test-file / --test-split gives the
   only honest measurement.
2. The pools here are TINY (val: 4 wrong of 21; train: 12 of 87).  Below ~20
   samples the inner-validation split degenerates, early stopping has nothing
   to measure, and none of the accuracies are statistically meaningful.  The
   script warns when a pool is that small; the warning is not a formality.

Usage
-----
    python ensembles.py \
        --checkpoint models/mlp_gestational_age.pt \
        --data processed_with_val/ptb_nptb_preprocessed.npz \
        --split val --test-split test \
        --out-dir ensembles_out
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# small utilities
# --------------------------------------------------------------------------- #

def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def human(n: int) -> str:
    return f"{n:,}"


def fmt(v: Optional[float], nd: int = 4) -> str:
    return "n/a" if v is None else f"{v:.{nd}f}"


# --------------------------------------------------------------------------- #
# task spec: how "wrong" and "loss" are defined for this head
# --------------------------------------------------------------------------- #

class TaskSpec:
    """
    Bridges classification and regression heads.

    classification : n_out = C, prediction = argmax, loss = cross-entropy
    regression     : n_out = 1, prediction = which side of `thr_scaled` the
                     output falls on, loss = L1 (matching the base model)
    """

    def __init__(self, mode: str, n_out: int, thr_scaled: Optional[float] = None,
                 lo: float = 0.0, span: float = 1.0, unit: str = "days"):
        self.mode, self.n_out = mode, n_out
        self.thr_scaled, self.lo, self.span, self.unit = thr_scaled, lo, span, unit
        self.n_groups = 2 if mode == "regression" else n_out

    # -- predictions --------------------------------------------------------
    def decide(self, out: torch.Tensor) -> torch.Tensor:
        """Map raw head output to the discrete decision we score."""
        if self.mode == "classification":
            return out.argmax(1)
        return (out.squeeze(-1) < self.thr_scaled).long()      # 1 = preterm

    def loss(self, out: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if self.mode == "classification":
            return F.cross_entropy(out, target.long())
        return F.l1_loss(out.squeeze(-1), target.float())

    def to_units(self, scaled: torch.Tensor) -> torch.Tensor:
        return self.lo + self.span * scaled

    def mae_units(self, out: torch.Tensor, target: torch.Tensor) -> Optional[float]:
        if self.mode != "regression":
            return None
        return float((self.to_units(out.squeeze(-1)) - self.to_units(target)).abs().mean())

    @property
    def group_names(self) -> List[str]:
        return ["term", "preterm"] if self.mode == "regression" else \
               [f"class{i}" for i in range(self.n_out)]


# --------------------------------------------------------------------------- #
# adapter: loading arrays  (npz / pt / pth)
# --------------------------------------------------------------------------- #

_X_KEYS = ("X", "x", "features", "feats", "inputs", "data")
_Y_KEYS = ("y", "Y", "labels", "label", "targets", "target")


class Split:
    """One data split: inputs, the regression/class target, and the group label."""

    def __init__(self, name: str, X: torch.Tensor, y: torch.Tensor,
                 group: torch.Tensor, y_units: Optional[torch.Tensor] = None):
        self.name, self.X, self.y, self.group, self.y_units = name, X, y, group, y_units

    def __len__(self) -> int:
        return int(self.X.shape[0])


def _as_x(a) -> torch.Tensor:
    return torch.as_tensor(np.asarray(a)).float()


def load_split(path: str, split: str, args, task_mode_hint: Optional[str] = None
               ) -> Split:
    """
    Read one split.  Two layouts are supported:

    (a) a combined npz holding X_<split> / y_<split> (this repo's
        ptb_nptb_preprocessed.npz, which also carries preterm_<split> and
        y_<split>_days), selected with --split / --test-split;
    (b) a standalone file holding a single X / y pair.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(path)

    ext = os.path.splitext(path)[1].lower()
    if ext == ".npz":
        with np.load(path, allow_pickle=True) as z:
            c = {k: z[k] for k in z.files}
    elif ext in (".pt", ".pth"):
        obj = torch.load(path, map_location="cpu", weights_only=False)
        if not isinstance(obj, dict):
            if isinstance(obj, (list, tuple)) and len(obj) >= 2:
                obj = {"X": obj[0], "y": obj[1]}
            else:
                raise TypeError(f"unsupported object of type {type(obj)} in {path}")
        c = obj
    else:
        raise ValueError(f"unsupported data file extension {ext!r} ({path})")

    xk = args.x_key or (f"X_{split}" if f"X_{split}" in c else None)
    yk = args.y_key or (f"y_{split}" if f"y_{split}" in c else None)
    if xk is None:
        xk = next((k for k in _X_KEYS if k in c), None)
    if yk is None:
        yk = next((k for k in _Y_KEYS if k in c), None)
    if xk is None or yk is None:
        raise KeyError(
            f"could not find the arrays for split {split!r} in {path}. "
            f"Looked for X_{split}/y_{split} and the usual generic names. "
            f"Available keys: {sorted(c.keys())}. "
            f"Override with --x-key/--y-key.")

    X = _as_x(c[xk])
    y_raw = torch.as_tensor(np.asarray(c[yk])).reshape(-1)
    if X.shape[0] != y_raw.shape[0]:
        raise ValueError(f"x/y length mismatch: {tuple(X.shape)} vs {tuple(y_raw.shape)}")

    # group label = what we call "correct" against
    gk = args.group_key or (f"preterm_{split}" if f"preterm_{split}" in c else None)
    group = (torch.as_tensor(np.asarray(c[gk])).long().reshape(-1)
             if gk is not None else None)

    uk = f"y_{split}_days"
    y_units = (torch.as_tensor(np.asarray(c[uk])).float().reshape(-1)
               if uk in c else None)

    if task_mode_hint == "regression":
        y = y_raw.float()
        if group is None:
            raise KeyError(
                f"regression head needs a group label to define 'misclassified'; "
                f"no preterm_{split} in {path}. Pass --group-key.")
    else:
        y = y_raw.long()
        if group is None:
            group = y.clone()

    print(f"[data] split {split!r}: X{tuple(X.shape)} from '{xk}', target from '{yk}'"
          + (f", group from '{gk}'" if gk else "")
          + (f", units from '{uk}'" if y_units is not None else ""))
    return Split(split, X, y, group, y_units)


def export_splits(path: str, out_dir: str, splits: Sequence[str]) -> None:
    """Write each split of a combined npz out as its own npz file."""
    os.makedirs(out_dir, exist_ok=True)
    with np.load(path, allow_pickle=True) as z:
        c = {k: z[k] for k in z.files}
    for s in splits:
        if f"X_{s}" not in c:
            print(f"[export] no X_{s} in {path}; skipping")
            continue
        payload = {"X": c[f"X_{s}"], "y": c[f"y_{s}"]}
        for extra, key in (("y_days", f"y_{s}_days"), ("preterm", f"preterm_{s}"),
                           ("idx", f"idx_{s}")):
            if key in c:
                payload[extra] = c[key]
        if "feature_names" in c:
            payload["feature_names"] = c["feature_names"]
        dest = os.path.join(out_dir, f"{s}.npz")
        np.savez(dest, **payload)
        print(f"[export] {dest}  ({payload['X'].shape[0]} rows, "
              f"keys: {sorted(payload.keys())})")


# --------------------------------------------------------------------------- #
# adapter: loading the frozen base model
# --------------------------------------------------------------------------- #

_SD_KEYS = ("model_state_dict", "state_dict", "model", "net", "weights")


def extract_state_dict(obj: Any) -> Optional[Dict[str, torch.Tensor]]:
    if isinstance(obj, nn.Module):
        return None
    if isinstance(obj, dict):
        if obj and all(torch.is_tensor(v) for v in obj.values()):
            return obj
        for k in _SD_KEYS:
            if k in obj:
                inner = obj[k]
                if isinstance(inner, nn.Module):
                    return None
                if isinstance(inner, dict):
                    return inner
    raise TypeError("could not locate a state_dict inside the checkpoint")


def build_mlp_from_state_dict(sd: Dict[str, torch.Tensor],
                              activation: str = "relu") -> nn.Module:
    """
    Fallback architecture reconstruction: if the checkpoint is a plain stack of
    Linear layers, rebuild it as an nn.Sequential.  Used only when no explicit
    --model-module/--model-class is given and the checkpoint is not a live module.
    """
    lin_keys = [k for k in sd if k.endswith(".weight") and sd[k].ndim == 2]
    if not lin_keys:
        raise RuntimeError(
            "checkpoint has no 2-D .weight tensors; cannot auto-rebuild an MLP. "
            "Pass --model-module/--model-class so the real architecture is used."
        )

    def sort_key(k: str):
        prefix = k[: -len(".weight")]
        digits = [int(p) for p in prefix.replace(".", " ").split() if p.isdigit()]
        return (digits, prefix)

    lin_keys.sort(key=sort_key)
    act = {"relu": nn.ReLU, "gelu": nn.GELU, "tanh": nn.Tanh,
           "silu": nn.SiLU, "elu": nn.ELU}[activation]

    layers: List[nn.Module] = []
    mapping: List[Tuple[str, str]] = []
    for i, wk in enumerate(lin_keys):
        out_f, in_f = sd[wk].shape
        bk = wk[: -len("weight")] + "bias"
        layers.append(nn.Linear(in_f, out_f, bias=bk in sd))
        mapping.append((wk, bk))
        if i < len(lin_keys) - 1:
            layers.append(act())

    model = nn.Sequential(*layers)
    with torch.no_grad():
        li = 0
        for m in model:
            if isinstance(m, nn.Linear):
                wk, bk = mapping[li]
                m.weight.copy_(sd[wk])
                if m.bias is not None and bk in sd:
                    m.bias.copy_(sd[bk])
                li += 1
    print(f"[model] auto-rebuilt an MLP with {len(mapping)} Linear layers "
          f"from checkpoint keys: {[k for k, _ in mapping]}")
    return model


def auto_build_from_arch(sd: Dict[str, torch.Tensor], arch: Dict[str, Any],
                         module_name: str) -> Optional[nn.Module]:
    """
    Many checkpoints store the hyper-parameters they were built with.  Import the
    project module, find its nn.Module subclasses, and instantiate whichever one
    accepts those hyper-parameters and accepts this state_dict.
    """
    import inspect
    try:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        mod = __import__(module_name, fromlist=["*"])
    except Exception as exc:                                   # noqa: BLE001
        print(f"[model] could not import {module_name!r} ({exc}); "
              f"falling back to generic reconstruction")
        return None

    cands = [getattr(mod, n) for n in dir(mod)
             if isinstance(getattr(mod, n, None), type)
             and issubclass(getattr(mod, n), nn.Module)
             and getattr(mod, n) is not nn.Module]

    for cls in cands:
        try:
            params = inspect.signature(cls.__init__).parameters
            kwargs = {k: v for k, v in arch.items() if k in params}
            pos = []
            for name, prm in list(params.items())[1:]:
                if prm.default is inspect.Parameter.empty and name not in kwargs:
                    if name in arch:
                        pos.append(arch[name])
                    else:
                        raise TypeError(f"no value for required arg {name!r}")
            model = cls(*pos, **kwargs)
            model.load_state_dict(sd, strict=True)
            print(f"[model] rebuilt {module_name}.{cls.__name__} from the "
                  f"checkpoint's architecture dict: {kwargs or pos}")
            return model
        except Exception:                                      # noqa: BLE001
            continue
    return None


def import_model_class(module_name: str, class_name: str):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    mod = __import__(module_name, fromlist=[class_name])
    if not hasattr(mod, class_name):
        cands = [n for n in dir(mod)
                 if isinstance(getattr(mod, n, None), type)
                 and issubclass(getattr(mod, n), nn.Module)]
        raise AttributeError(
            f"{module_name!r} has no attribute {class_name!r}; "
            f"available nn.Module subclasses: {cands}")
    return getattr(mod, class_name)


def load_base_model(args) -> nn.Module:
    obj = torch.load(args.checkpoint, map_location="cpu", weights_only=False)

    if isinstance(obj, nn.Module):
        print("[model] checkpoint contains a live nn.Module")
        return obj.eval()
    if isinstance(obj, dict):
        for k in _SD_KEYS:
            if isinstance(obj.get(k), nn.Module):
                print(f"[model] checkpoint['{k}'] is a live nn.Module")
                return obj[k].eval()

    sd = extract_state_dict(obj)

    if not args.model_class and isinstance(obj, dict) and isinstance(obj.get("architecture"), dict):
        auto = auto_build_from_arch(sd, obj["architecture"], args.model_module)
        if auto is not None:
            return auto.eval()

    if args.model_class:
        kwargs = json.loads(args.model_kwargs) if args.model_kwargs else {}
        cls = import_model_class(args.model_module, args.model_class)
        model = cls(**kwargs)
        missing, unexpected = model.load_state_dict(sd, strict=False)
        print(f"[model] built {args.model_module}.{args.model_class}(**{kwargs}); "
              f"missing={list(missing)} unexpected={list(unexpected)}")
        return model.eval()

    return build_mlp_from_state_dict(sd, args.mlp_activation).eval()


def find_last_linear(model: nn.Module, name_hint: Optional[str]
                     ) -> Tuple[str, nn.Linear]:
    linears = [(n, m) for n, m in model.named_modules() if isinstance(m, nn.Linear)]
    if not linears:
        raise RuntimeError("model contains no nn.Linear layer to attach delta_w to")
    if name_hint:
        for n, m in linears:
            if n == name_hint:
                return n, m
        raise KeyError(f"--head-name {name_hint!r} not found; "
                       f"Linear layers are: {[n for n, _ in linears]}")
    return linears[-1]


# --------------------------------------------------------------------------- #
# feature extraction: run the frozen trunk, capture the last layer's input
# --------------------------------------------------------------------------- #

@torch.no_grad()
def extract_features(model: nn.Module, head: nn.Linear, x: torch.Tensor,
                     device: torch.device, batch_size: int
                     ) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return (penultimate features, base logits) for every row of x."""
    model.to(device).eval()
    captured: List[torch.Tensor] = []

    def pre_hook(_module, inputs):
        captured.append(inputs[0].detach().flatten(1).float().cpu())

    handle = head.register_forward_pre_hook(pre_hook)
    feats_all, logits_all = [], []
    try:
        for i in range(0, x.shape[0], batch_size):
            captured.clear()
            out = model(x[i:i + batch_size].to(device))
            if isinstance(out, (tuple, list)):
                out = out[0]
            if not captured:
                raise RuntimeError("forward pass never reached the chosen head layer")
            out = out.detach().float().cpu()
            if out.dim() == 1:
                out = out.unsqueeze(-1)     # models whose forward() squeezes a
                                            # single-output head (e.g. GestationalAgeMLP)
            feats_all.append(captured[-1])
            logits_all.append(out)
    finally:
        handle.remove()

    base_out = torch.cat(logits_all)
    n_out = head.weight.shape[0]
    if base_out.shape[-1] != n_out:
        raise RuntimeError(
            f"base output has {base_out.shape[-1]} columns but the head "
            f"'{head}' has {n_out}; the captured layer is probably not the "
            f"final one — set --head-name explicitly.")
    return torch.cat(feats_all), base_out


# --------------------------------------------------------------------------- #
# one ensemble member: a single delta_w on top of the frozen last layer
# --------------------------------------------------------------------------- #

class DeltaWHead(nn.Module):
    """W + delta_W, b + delta_b.  Only the deltas are trainable."""

    def __init__(self, W: torch.Tensor, b: Optional[torch.Tensor],
                 init_std: float, seed: int):
        super().__init__()
        C, D = W.shape
        self.register_buffer("W", W.clone())
        self.register_buffer("b", b.clone() if b is not None else torch.zeros(C))

        g = torch.Generator().manual_seed(seed)
        self.delta_W = nn.Parameter(torch.randn(C, D, generator=g) * init_std)
        self.delta_b = nn.Parameter(torch.zeros(C))

    def forward(self, feats: torch.Tensor) -> torch.Tensor:        # [B, C]
        return F.linear(feats, self.W + self.delta_W, self.b + self.delta_b)

    def delta_norm(self) -> torch.Tensor:
        return self.delta_W.pow(2).sum() + self.delta_b.pow(2).sum()

    def delta_rel(self) -> float:
        """||delta_W|| / ||W||  — how far this member drifted from the base layer."""
        return float(self.delta_W.norm() / self.W.norm().clamp_min(1e-12))


# --------------------------------------------------------------------------- #
# training one member, with early stopping
# --------------------------------------------------------------------------- #

def stratified_split(y: torch.Tensor, val_frac: float, seed: int
                     ) -> Tuple[torch.Tensor, torch.Tensor]:
    """Class-stratified index split; every class keeps >=1 training sample."""
    g = torch.Generator().manual_seed(seed)
    tr_idx, va_idx = [], []
    for c in y.unique():
        idx = (y == c).nonzero(as_tuple=True)[0]
        idx = idx[torch.randperm(idx.numel(), generator=g)]
        n_va = int(round(val_frac * idx.numel()))
        n_va = min(n_va, max(idx.numel() - 1, 0))       # never starve the train side
        va_idx.append(idx[:n_va])
        tr_idx.append(idx[n_va:])
    tr = torch.cat(tr_idx) if tr_idx else torch.empty(0, dtype=torch.long)
    va = torch.cat(va_idx) if va_idx else torch.empty(0, dtype=torch.long)
    return tr[torch.randperm(tr.numel(), generator=g)], va


def train_member(feats: torch.Tensor, target: torch.Tensor, group: torch.Tensor,
                 W: torch.Tensor, b: Optional[torch.Tensor], args, k: int,
                 device: torch.device, task: TaskSpec
                 ) -> Tuple[DeltaWHead, Dict[str, Any]]:
    """
    Train one delta_w member on its pool.  `target` drives the loss (class index
    or scaled regression target); `group` drives stratification and scoring.
    """
    seed = args.seed + 1000 * k
    tr_idx, va_idx = stratified_split(group, args.val_frac, seed)

    head = DeltaWHead(W, b, args.init_std, seed).to(device)
    opt = torch.optim.AdamW([head.delta_W, head.delta_b], lr=args.lr, weight_decay=0.0)

    f_tr, t_tr, g_tr = feats[tr_idx].to(device), target[tr_idx].to(device), group[tr_idx].to(device)
    f_va, t_va, g_va = feats[va_idx].to(device), target[va_idx].to(device), group[va_idx].to(device)

    best = {"score": float("inf"), "epoch": -1, "state": copy.deepcopy(head.state_dict())}
    bad_epochs, history, epochs_run = 0, [], 0
    bs = min(args.batch_size, max(int(tr_idx.numel()), 1))

    def evaluate(f, t, g):
        if not f.numel():
            return None, None, None
        out = head(f)
        return (float(task.loss(out, t)),
                float((task.decide(out) == g).float().mean()),
                task.mae_units(out, t))

    for epoch in range(1, args.epochs + 1):
        epochs_run = epoch
        head.train()
        perm = torch.randperm(int(tr_idx.numel()), device=device)
        tot_loss, tot_n = 0.0, 0

        for s in range(0, perm.numel(), bs):
            sel = perm[s:s + bs]
            loss = task.loss(head(f_tr[sel]), t_tr[sel]) + args.delta_l2 * head.delta_norm()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if args.grad_clip > 0:
                nn.utils.clip_grad_norm_([head.delta_W, head.delta_b], args.grad_clip)
            opt.step()
            tot_loss += float(loss) * sel.numel()
            tot_n += int(sel.numel())

        head.eval()
        with torch.no_grad():
            tr_loss, tr_acc, tr_mae = evaluate(f_tr, t_tr, g_tr)
            va_loss, va_acc, va_mae = evaluate(f_va, t_va, g_va)
        if va_loss is None:                 # pool too small to hold anything out
            va_loss, va_acc, va_mae = tr_loss, tr_acc, tr_mae

        score = -va_acc if args.early_stop_on == "acc" else va_loss
        history.append({"epoch": epoch, "train_loss": tot_loss / max(tot_n, 1),
                        "train_acc": tr_acc, "train_mae_units": tr_mae,
                        "val_loss": va_loss, "val_acc": va_acc, "val_mae_units": va_mae})

        if epoch < args.min_epochs:
            # warm-up: keep the latest weights as the incumbent, don't count patience
            best = {"score": score, "epoch": epoch,
                    "state": copy.deepcopy(head.state_dict())}
        elif score < best["score"] - args.min_delta or best["epoch"] < args.min_epochs:
            best = {"score": score, "epoch": epoch,
                    "state": copy.deepcopy(head.state_dict())}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                break

        if args.verbose and (epoch % args.log_every == 0 or epoch == 1):
            h = history[-1]
            extra = "" if tr_mae is None else f"  train_mae {tr_mae:.2f}{task.unit[0]}"
            print(f"    epoch {epoch:4d}  train_loss {h['train_loss']:.4f}  "
                  f"train_acc {tr_acc:.4f}  val_loss {va_loss:.4f}  "
                  f"val_acc {va_acc:.4f}{extra}")

    head.load_state_dict(best["state"])
    head.eval()

    info = {"epochs_run": epochs_run, "best_epoch": best["epoch"],
            "early_stopped": epochs_run < args.epochs,
            "n_train": int(tr_idx.numel()), "n_inner_val": int(va_idx.numel()),
            "delta_rel_norm": head.delta_rel(), "history": history}
    with torch.no_grad():
        _, info["train_acc"], info["train_mae_units"] = evaluate(f_tr, t_tr, g_tr)
        _, info["inner_val_acc"], info["inner_val_mae_units"] = evaluate(f_va, t_va, g_va)
    return head, info


# --------------------------------------------------------------------------- #
# statistics
# --------------------------------------------------------------------------- #

def pool_stats(y: torch.Tensor, n_groups: int, n_original: int,
               n_previous: int) -> Dict[str, Any]:
    n = int(y.numel())
    counts = torch.bincount(y, minlength=n_groups)
    hist = counts.tolist()
    p = np.asarray(hist, dtype=float)
    p = p[p > 0] / max(n, 1)
    return {
        "n_samples": n,
        "frac_of_original": n / max(n_original, 1),
        "frac_of_previous": n / max(n_previous, 1),
        "shrink_vs_previous": 1.0 - n / max(n_previous, 1),
        "group_counts": hist,
        "n_groups_present": int((counts > 0).sum()),
        "group_entropy_nats": float(-(p * np.log(p)).sum()) if p.size else 0.0,
        "majority_group_frac": (max(hist) / n) if n else 0.0,
        "min_group_count": int(counts[counts > 0].min()) if n else 0,
    }


def print_member_table(rows: List[Dict[str, Any]], n_original: int,
                       task: TaskSpec) -> None:
    reg = task.mode == "regression"
    u = task.unit[0]
    print("\n" + "=" * 118)
    print("TRAINING-SAMPLE STATISTICS PER ENSEMBLE MEMBER")
    print("=" * 118)
    mae_h = f"{'tr_mae':>8} {'va_mae':>8} " if reg else ""
    print(f"{'member':>6} {'pool':>7} {'train':>7} {'innerval':>9} {'%orig':>7} "
          f"{'%prev':>7} {'grp':>4} {'ep/best':>9} {'|dW|/|W|':>9} "
          f"{mae_h}{'tr_acc':>8} {'val_acc':>8} {'solved':>7} {'left':>6}")
    print("-" * 118)
    for r in rows:
        ep = f"{r['epochs_run']}/{r['best_epoch']}"
        mae_c = ""
        if reg:
            tm, vm = r.get("train_mae_units"), r.get("inner_val_mae_units")
            mae_c = (f"{('n/a' if tm is None else f'{tm:.2f}'):>8} "
                     f"{('n/a' if vm is None else f'{vm:.2f}'):>8} ")
        print(f"{r['member']:>6} {human(r['n_pool']):>7} {human(r['n_train']):>7} "
              f"{human(r['n_inner_val']):>9} "
              f"{100 * r['n_pool'] / max(n_original, 1):>6.2f}% "
              f"{100 * r['frac_of_previous']:>6.2f}% {r['n_groups_present']:>4} "
              f"{ep:>9} {r['delta_rel_norm']:>9.4f} {mae_c}"
              f"{fmt(r['train_acc']):>8} {fmt(r['inner_val_acc']):>8} "
              f"{human(r['n_solved']):>7} {human(r['n_left']):>6}")
    print("-" * 118)
    print("pool           = samples entering this member (wrong for the base + every earlier member)")
    print("train/innerval = early-stopping split of that pool")
    print("|dW|/|W|       = how far this member's delta drifted from the frozen last layer")
    print("solved / left  = of its own pool, what this member fixes and what it hands on")
    if reg:
        print(f"tr_mae/va_mae  = mean absolute error in {task.unit}")
        print(f"tr_acc/val_acc = accuracy of the side-of-threshold decision")
    print("tr_acc is measured on data the member trained on; val_acc is the only")
    print("held-out number in this table.")
    print("=" * 118 + "\n")


# --------------------------------------------------------------------------- #
# optional genuinely-held-out evaluation with confidence routing
# --------------------------------------------------------------------------- #

@torch.no_grad()
def routed_eval(feats: torch.Tensor, group: torch.Tensor, base_out: torch.Tensor,
                members: List[DeltaWHead], device: torch.device,
                task: TaskSpec, threshold: float,
                target: Optional[torch.Tensor] = None) -> Dict[str, Any]:
    """
    At test time nothing tells us which member owns a sample, so we route by
    confidence.  For a classifier that is max softmax probability.  For a
    regressor there is no probability, so confidence is the distance of the
    prediction from the decision threshold, normalised by --route-threshold
    expressed in target units: predictions sitting near the boundary are the
    uncertain ones and get handed down the chain.
    """
    f = feats.to(device)
    outs = [base_out.to(device)] + [m(f) for m in members]

    def conf_of(o: torch.Tensor) -> torch.Tensor:
        if task.mode == "classification":
            return o.softmax(-1).max(1).values
        margin = (o.squeeze(-1) - task.thr_scaled).abs() * task.span
        return (margin / max(threshold, 1e-8)).clamp(max=1.0)

    thr = threshold if task.mode == "classification" else 1.0
    pred = task.decide(outs[0]).clone()
    keep = outs[0].clone()
    conf = conf_of(outs[0])
    routed_to = torch.zeros(f.shape[0], dtype=torch.long, device=device)
    unresolved = conf < thr

    for k, o in enumerate(outs[1:], start=1):
        if not unresolved.any():
            break
        c, p = conf_of(o), task.decide(o)
        take = unresolved & (c >= thr)
        if k == len(outs) - 1:
            take = unresolved                       # last member mops up
        pred[take], conf[take], routed_to[take] = p[take], c[take], k
        keep[take] = o[take]
        unresolved = unresolved & ~take

    g = group.to(device)
    base_acc = float((task.decide(outs[0]) == g).float().mean())
    routed_acc = float((pred == g).float().mean())
    res = {"base_acc": base_acc, "routed_acc": routed_acc,
           "delta_acc": routed_acc - base_acc,
           "routed_counts": torch.bincount(routed_to, minlength=len(outs)).tolist(),
           "threshold": threshold}
    if target is not None and task.mode == "regression":
        t = target.to(device)
        res["base_mae_units"] = task.mae_units(outs[0], t)
        res["routed_mae_units"] = task.mae_units(keep, t)
    return res


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #

def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Sequentially grown last-layer delta_w ensemble: each member "
                    "trains on what the previous member got wrong.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    g = p.add_argument_group("inputs")
    g.add_argument("--checkpoint", default="models/mlp_gestational_age.pt",
                   help="saved model (.pt/.pth)")
    g.add_argument("--data", default="processed_with_val/ptb_nptb_preprocessed.npz",
                   help="npz holding the splits (X_<split>/y_<split>) or a single X/y pair")
    g.add_argument("--split", default="val",
                   help="split the ensemble is grown on")
    g.add_argument("--test-split", default=None,
                   help="split for the held-out routed evaluation, e.g. 'test'")
    g.add_argument("--test-file", default=None,
                   help="separate file for the held-out evaluation (overrides --test-split)")
    g.add_argument("--x-key", default=None, help="explicit key for the inputs")
    g.add_argument("--y-key", default=None, help="explicit key for the target")
    g.add_argument("--group-key", default=None,
                   help="explicit key for the label defining 'correct' "
                        "(default: preterm_<split> if present)")
    g.add_argument("--export-splits", default=None, metavar="DIR",
                   help="also write each split of --data out as DIR/<split>.npz and exit")
    g.add_argument("--head-name", default=None,
                   help="named_modules() name of the last Linear (default: the last one)")
    g.add_argument("--model-module", default="train",
                   help="module to import the model class from, if needed")
    g.add_argument("--model-class", default=None,
                   help="model class name; omit to auto-detect from the checkpoint")
    g.add_argument("--model-kwargs", default=None, help="JSON kwargs for the model class")
    g.add_argument("--mlp-activation", default="relu",
                   choices=["relu", "gelu", "tanh", "silu", "elu"],
                   help="activation used when auto-rebuilding a generic MLP")

    g = p.add_argument_group("task")
    g.add_argument("--task", default="auto",
                   choices=["auto", "classification", "regression"],
                   help="auto: regression when the head has a single output")
    g.add_argument("--threshold-units", type=float, default=None,
                   help="regression decision boundary in target units "
                        "(default: preterm_threshold_days from metadata.json, else 259)")
    g.add_argument("--metadata", default=None,
                   help="metadata.json next to --data (default: alongside it)")

    g = p.add_argument_group("ensemble growth")
    g.add_argument("--max-members", type=int, default=8,
                   help="cap on how many members the ensemble grows to")
    g.add_argument("--min-pool-samples", type=int, default=8,
                   help="stop growing once the misclassified pool is smaller than this")
    g.add_argument("--warn-pool-samples", type=int, default=20,
                   help="warn that results are not statistically meaningful below this")
    g.add_argument("--init-std", type=float, default=1e-3, help="delta_w init scale")

    g = p.add_argument_group("optimisation / early stopping")
    g.add_argument("--epochs", type=int, default=300)
    g.add_argument("--min-epochs", type=int, default=10,
                   help="warm-up epochs before early stopping may fire; without it "
                        "the lowest inner-val loss is often epoch 1 (delta ~ 0, i.e. "
                        "'do nothing') and the member learns nothing")
    g.add_argument("--patience", type=int, default=25)
    g.add_argument("--min-delta", type=float, default=1e-4)
    g.add_argument("--early-stop-on", default="loss", choices=["loss", "acc"])
    g.add_argument("--val-frac", type=float, default=0.2,
                   help="inner validation fraction carved out of each member's pool")
    g.add_argument("--lr", type=float, default=1e-3)
    g.add_argument("--delta-l2", type=float, default=1e-4,
                   help="L2 pull of delta_w back towards zero (i.e. towards W)")
    g.add_argument("--grad-clip", type=float, default=1.0)
    g.add_argument("--batch-size", type=int, default=256)
    g.add_argument("--feature-batch-size", type=int, default=512)

    g = p.add_argument_group("misc")
    g.add_argument("--route-threshold", type=float, default=0.9,
                   help="classification: min softmax confidence to accept a stage. "
                        "regression: margin from the boundary, in target units, "
                        "below which a sample is handed to the next member")
    g.add_argument("--out-dir", default="ensembles_out")
    g.add_argument("--device", default="auto")
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--log-every", type=int, default=25)
    g.add_argument("--verbose", action="store_true")
    return p


def resolve_task(args, ckpt_obj: Any, n_out: int) -> TaskSpec:
    mode = args.task
    if mode == "auto":
        mode = "regression" if n_out == 1 else "classification"
    if mode == "classification":
        return TaskSpec("classification", n_out)

    meta_path = args.metadata or os.path.join(os.path.dirname(args.data), "metadata.json")
    meta = {}
    if os.path.exists(meta_path):
        with open(meta_path) as fh:
            meta = json.load(fh)

    lo = (ckpt_obj.get("target_min_days") if isinstance(ckpt_obj, dict) else None)
    span = (ckpt_obj.get("days_per_scaled_unit") if isinstance(ckpt_obj, dict) else None)
    lo = float(lo if lo is not None else meta.get("target_min_days", 0.0))
    span = float(span if span is not None else meta.get("days_per_scaled_unit", 1.0))
    scaled = bool(ckpt_obj.get("scale_target", meta.get("scale_target", True))
                  if isinstance(ckpt_obj, dict) else meta.get("scale_target", True))

    thr_units = args.threshold_units
    if thr_units is None:
        thr_units = float(meta.get("preterm_threshold_days", 259.0))
    thr_scaled = (thr_units - lo) / span if scaled else thr_units

    print(f"[task] regression head -> 'misclassified' = wrong side of "
          f"{thr_units:g} days (scaled {thr_scaled:.4f}); "
          f"days = {lo:g} + {span:g} * y_scaled")
    return TaskSpec("regression", n_out, thr_scaled, lo, span, "days")


def main() -> None:
    args = build_argparser().parse_args()

    if args.export_splits:
        export_splits(args.data, args.export_splits, ("train", "val", "test"))
        return

    set_seed(args.seed)
    device = pick_device(args.device)
    os.makedirs(args.out_dir, exist_ok=True)
    t0 = time.time()
    print(f"[setup] device={device}  seed={args.seed}  out_dir={args.out_dir}")

    # ---- base model, frozen -------------------------------------------------
    ckpt_obj = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = load_base_model(args)
    for prm in model.parameters():
        prm.requires_grad_(False)
    head_name, head = find_last_linear(model, args.head_name)
    W = head.weight.detach().cpu().clone()
    b = head.bias.detach().cpu().clone() if head.bias is not None else None
    n_out, feat_dim = W.shape
    print(f"[model] last layer '{head_name}': W{tuple(W.shape)}"
          f"{'' if b is None else ' + b' + str(tuple(b.shape))}  "
          f"({n_out} output{'s' if n_out != 1 else ''}, {feat_dim}-d features)")

    task = resolve_task(args, ckpt_obj, n_out)

    # ---- the split the ensemble is grown on --------------------------------
    ds = load_split(args.data, args.split, args, task.mode)
    feats, base_out = extract_features(model, head, ds.X, device, args.feature_batch_size)
    base_correct = task.decide(base_out) == ds.group
    n_total = len(ds)
    n_base_ok = int(base_correct.sum())
    base_acc = n_base_ok / max(n_total, 1)
    base_mae = task.mae_units(base_out, ds.y)
    print(f"[base] on split {args.split!r}: accuracy = {base_acc:.4f} "
          f"({human(n_base_ok)}/{human(n_total)}), "
          f"misclassified = {human(n_total - n_base_ok)}"
          + (f", MAE = {base_mae:.2f} {task.unit}" if base_mae is not None else ""))

    # ---- grow the ensemble one member at a time -----------------------------
    pool = (~base_correct).nonzero(as_tuple=True)[0]
    n_original, n_previous = int(pool.numel()), n_total
    members: List[DeltaWHead] = []
    rows: List[Dict[str, Any]] = []
    cumulative_solved = 0

    if 0 < n_original < args.warn_pool_samples:
        print(f"\n  !! WARNING: only {human(n_original)} misclassified samples to work "
              f"with.\n  !! With a pool this small the inner-validation split is 0-2 "
              f"samples, early stopping\n  !! has nothing to measure, and every accuracy "
              f"below is statistical noise.\n  !! Consider --split train (a larger pool) "
              f"or treat the output as a smoke test only.")

    for k in range(1, args.max_members + 1):
        n_pool = int(pool.numel())
        if n_pool < args.min_pool_samples:
            print(f"\n[member {k}] pool is down to {human(n_pool)} samples "
                  f"(< --min-pool-samples={args.min_pool_samples}); "
                  f"stopping ensemble growth.")
            break

        f_pool, t_pool, g_pool = feats[pool], ds.y[pool], ds.group[pool]
        st = pool_stats(g_pool, task.n_groups, n_original, n_previous)
        src_txt = "the frozen base model" if k == 1 else f"member {k - 1}"
        print(f"\n[member {k}] training on the {human(n_pool)} samples {src_txt} got wrong "
              f"({100 * n_pool / max(n_original, 1):.2f}% of the base model's "
              f"misclassified set, {100 * st['frac_of_previous']:.2f}% of the "
              f"previous pool); group counts "
              f"{dict(zip(task.group_names, st['group_counts']))}")

        member, info = train_member(f_pool, t_pool, g_pool, W, b, args, k, device, task)
        members.append(member)

        with torch.no_grad():
            correct = task.decide(member(f_pool.to(device))).cpu() == g_pool
        n_solved = int(correct.sum())
        next_pool = pool[(~correct).nonzero(as_tuple=True)[0]]
        cumulative_solved += n_solved

        row = {"member": k, "n_pool": n_pool, "n_solved": n_solved,
               "n_left": int(next_pool.numel()),
               "member_acc_on_pool": n_solved / max(n_pool, 1),
               "cumulative_solved": cumulative_solved,
               "oracle_cascade_acc": (n_base_ok + cumulative_solved) / max(n_total, 1),
               **st, **{kk: vv for kk, vv in info.items() if kk != "history"},
               "history": info["history"]}
        rows.append(row)

        mae_txt = ("" if info.get("train_mae_units") is None
                   else f", train_mae={info['train_mae_units']:.2f}{task.unit[0]}")
        print(f"[member {k}] early stop at epoch {info['best_epoch']} "
              f"(ran {info['epochs_run']}), train_acc={fmt(info['train_acc'])}, "
              f"inner_val_acc={fmt(info['inner_val_acc'])}, "
              f"|dW|/|W|={info['delta_rel_norm']:.4f}{mae_txt}  -> solved "
              f"{human(n_solved)}/{human(n_pool)} "
              f"({100 * n_solved / max(n_pool, 1):.2f}%), handing "
              f"{human(int(next_pool.numel()))} to member {k + 1}")

        torch.save({"member": k, "head_name": head_name, "task": task.mode,
                    "delta_W": member.delta_W.detach().cpu(),
                    "delta_b": member.delta_b.detach().cpu(),
                    "n_pool": n_pool, "n_train": info["n_train"]},
                   os.path.join(args.out_dir, f"member{k}_delta.pt"))

        n_previous, pool = n_pool, next_pool
        if pool.numel() == 0:
            print(f"[member {k}] pool exhausted; stopping ensemble growth.")
            break

    if not rows:
        print(f"\nNo members were grown: the pool of {human(n_original)} misclassified "
              f"samples is already below --min-pool-samples={args.min_pool_samples}.")
        return

    # ---- reporting ----------------------------------------------------------
    print_member_table(rows, n_original, task)

    print("TRAINING-SET SHRINKAGE")
    traj = [n_total, n_original] + [r["n_left"] for r in rows]
    labels_ = [f"split '{args.split}'", "wrong after base model"] + \
              [f"wrong after member {r['member']}" for r in rows]
    for lab, cnt in zip(labels_, traj):
        bar = "#" * int(round(56 * cnt / max(n_total, 1)))
        print(f"  {lab:<28} {human(cnt):>9}  {100 * cnt / max(n_total, 1):>6.2f}%  {bar}")

    final_wrong = traj[-1]
    print(f"\n  members grown            : {len(members)}")
    print(f"  base accuracy            : {base_acc:.4f}")
    print(f"  cascade (oracle-routed)  : {1 - final_wrong / max(n_total, 1):.4f}  "
          f"<- upper bound: assumes a perfect router at test time")
    print(f"  samples recovered        : {human(n_original - final_wrong)} of "
          f"{human(n_original)} originally misclassified")

    summary: Dict[str, Any] = {
        "args": vars(args), "head_name": head_name, "task": task.mode,
        "n_out": n_out, "feature_dim": feat_dim, "split": args.split,
        "n_split": n_total, "base_acc": base_acc, "base_mae_units": base_mae,
        "n_misclassified_by_base": n_original, "n_members": len(members),
        "members": rows, "sample_trajectory": traj,
        "final_still_wrong": final_wrong,
        "oracle_cascade_acc": 1 - final_wrong / max(n_total, 1),
        "wall_time_s": time.time() - t0,
    }

    # ---- optional held-out check -------------------------------------------
    if (args.test_file or args.test_split) and members:
        if args.test_file:
            te = load_split(args.test_file, args.test_split or "test", args, task.mode)
        else:
            te = load_split(args.data, args.test_split, args, task.mode)
        f_te, o_te = extract_features(model, head, te.X, device, args.feature_batch_size)
        res = routed_eval(f_te, te.group, o_te, members, device, task,
                          args.route_threshold, te.y)
        summary["held_out"] = res
        print(f"\nHELD-OUT EVALUATION on {len(te)} samples "
              f"(confidence routing, threshold {args.route_threshold})")
        print(f"  base accuracy   : {res['base_acc']:.4f}")
        print(f"  routed ensemble : {res['routed_acc']:.4f}  ({res['delta_acc']:+.4f})")
        if res.get("base_mae_units") is not None:
            print(f"  base MAE        : {res['base_mae_units']:.2f} {task.unit}")
            print(f"  routed MAE      : {res['routed_mae_units']:.2f} {task.unit}")
        print(f"  samples handled per stage (index 0 = base): {res['routed_counts']}")

    out_json = os.path.join(args.out_dir, "ensemble_summary.json")
    with open(out_json, "w") as fh:
        json.dump(summary, fh, indent=2, default=float)
    print(f"\n[done] {time.time() - t0:.1f}s — {len(members)} member deltas + "
          f"{out_json} written to {args.out_dir}/")


if __name__ == "__main__":
    main()
