"""All flags. Every field of Cfg is also a command-line flag: --<field> <value>."""
import argparse
from dataclasses import MISSING, dataclass, field, fields
from typing import List


@dataclass
class Cfg:
    # io
    run_name: str = "cascade_v1"
    out_root: str = "runs"
    plot_root: str = "plots"
    data: str = "synthetic"          # "synthetic" | path/to/splits.npz | path/to/table.csv (see data.py)
    target_col: str = "ga_days"      # csv only
    split_col: str = "split"         # csv only; values train / val / test
    feature_cols: str = ""           # csv only; comma-separated, empty = all numeric non-target columns
    device: str = "auto"             # "auto" (cuda if available) | "cpu" | "cuda" | "cuda:<i>"
    seeds: List[int] = field(default_factory=lambda: [0, 1, 2, 3, 4])
    verbose: bool = True

    # Stage A loss (class-balanced asymmetric around tau)
    tau: float = 259.0
    omega: float = 1.5
    R: float = 1.5

    # Stage A: base model
    base_arch: str = "mlp_8x2"       # "mlp_<width>x<depth>" or "linear"
    base_lr: float = 1e-3
    base_wd: float = 1e-4
    base_bs: int = 64
    base_epochs: int = 1000
    base_loss: str = "cb_asym"       # Stage A training + early-stopping loss: "cb_asym" (CBAsymLoss, original) | "mse" | "l1"
                                     # (plain, unweighted; mse in standardised-y units). Stage B / router always use CBAsymLoss.
    base_dropout: float = 0.0        # dropout after each backbone ReLU (0 = none, original)
    base_optim: str = "adam"         # "adam" (original; L2 via weight_decay) | "adamw" (decoupled weight decay)
    base_patience: int = 50

    # Stage B: WTA heads 1 and 2
    head_arch: str = "linear"        # HEAD_ARCH: "linear" | "mlp"
    head_hidden: int = 16
    head_init: str = "copy_noise"    # HEAD_INIT: "copy_noise" | "random"
    head_noise: float = 0.05         # sd of the init noise, in standardised-output units
    antithetic: bool = True          # head 2 gets minus head 1's noise, so they start on opposite sides of head 0
    eps_wta: float = 0.05            # EPS_WTA
    heads_lr: float = 1e-3
    heads_wd: float = 1e-4
    heads_bs: int = 64
    heads_epochs: int = 500
    heads_patience: int = 30
    train_on: str = "all"            # TRAIN_ON: "all" | "misclassified"
    miscls_rule: str = "side"        # "side" (wrong side of tau) | "days" (|err| > miscls_days) | "either"
    miscls_days: float = 14.0        # MISCLS_DAYS
    canon_heads: bool = True         # after Stage B, relabel so head 1 has the lower mean prediction

    # out-of-fold
    k_folds: int = 5

    # router
    router_ctx: str = "x"            # "x" (standardised raw input; same space across folds) | "z" (backbone embedding, original spec) | "none"
    router_state: str = "t_prev"     # what the judge sees of S_{t-1}: "none" (original) | "t" (match index) | "t_prev" (t + a_{t-1})
    router_state_fill: str = "real"  # ablation of that state block, same shape: "real" | "zeros" | "random" (fresh N(0,1) per call)
    emb_dim: int = 8
    router_hidden: int = 64
    reward_fn: str = "abs"           # REWARD_FN: "abs" | "asym"
    random_order: bool = False       # RANDOM_ORDER
    modes: List[str] = field(default_factory=lambda: ["rloo", "exact", "supervised", "rloo_explore", "exact_entropy"])
    M: int = 8
    router_lr: float = 1e-3
    router_wd: float = 1e-4
    router_bs: int = 32
    router_epochs: int = 500
    router_patience: int = 30
    beta0: float = 0.01              # plain "rloo" only
    beta_anneal_epochs: int = 100    # plain "rloo": beta goes linearly from beta0 to 0 over this many epochs

    # exploration-first schedule (modes rloo_explore, exact_entropy)
    eps_start: float = 1.0           # EPS_START
    eps_end: float = 0.0             # EPS_END
    explore_frac: float = 0.3        # EXPLORE_FRAC: eps reaches eps_end, beta reaches 0, selection starts here
    eps_hold: float = 0.1            # EPS_HOLD: first 10% of epochs held at eps_start
    rho_max: float = 10.0            # RHO_MAX
    adv_norm: bool = True            # ADV_NORM (rloo_explore only)
    beta_start_norm: float = 0.05    # BETA_START with ADV_NORM
    beta_start_days: float = 1.0     # BETA_START without ADV_NORM, and for exact_entropy (days per nat)
    grad_clip: float = 1.0
    sup_weighted: bool = True        # supervised router: weight each match's BCE by |reward gap|

    # gradient check
    gc_Ms: List[int] = field(default_factory=lambda: [8, 64, 512, 4096])
    gc_reps: int = 20
    gc_batch: int = 64
    gc_train_epochs: int = 20
    gc_seeds: List[int] = field(default_factory=lambda: [0])
    gc_is_eps: List[float] = field(default_factory=lambda: [0.5, 1.0])  # extra IS-RLOO checks at init

    # plots
    plot_mode: str = "rloo"
    plot_seed: int = 0

    def __post_init__(self):
        self.device = resolve_device(self.device)


def resolve_device(device):
    import torch

    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"--device {device} requested but torch sees no GPU")
    return device


def _str2bool(s):
    if s.lower() in ("1", "true", "yes", "y"):
        return True
    if s.lower() in ("0", "false", "no", "n"):
        return False
    raise argparse.ArgumentTypeError(f"not a bool: {s}")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for f in fields(Cfg):
        d = f.default if f.default is not MISSING else f.default_factory()
        if isinstance(d, bool):
            p.add_argument(f"--{f.name}", type=_str2bool, default=d)
        elif isinstance(d, list):
            p.add_argument(f"--{f.name}", nargs="+", type=type(d[0]), default=d)
        else:
            p.add_argument(f"--{f.name}", type=type(d), default=d)
    return Cfg(**vars(p.parse_args(argv)))
