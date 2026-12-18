"""All flags = cascade_router's Cfg + the PPO / actor-critic flags below. Every field is a --<field> flag."""
import argparse
from dataclasses import MISSING, dataclass, field, fields
from typing import List

from cascade_router.config import Cfg, _str2bool


@dataclass
class PPOCfg(Cfg):
    # overridden defaults
    run_name: str = "ppo_v1"
    modes: List[str] = field(default_factory=lambda: ["ppo"])
    gc_seeds: List[int] = field(default_factory=list)  # RLOO-vs-exact gradient check does not apply to PPO
    plot_mode: str = "ppo"

    # actor-critic network: shared trunk of ac_depth Linear+ReLU layers of width ac_width, then
    # actor head Linear(width, 1) -> switch logit, critic head Linear(width, 1) -> V(s_t)
    ac_width: int = 64
    ac_depth: int = 2

    # PPO. Everything else (M rollouts per sample, router_bs, router_lr / wd, grad_clip, epochs, patience,
    # beta0 + beta_anneal_epochs entropy schedule, early stopping) is the same as plain "rloo".
    ppo_epochs: int = 4              # optimisation passes over each rollout batch
    ppo_minibatches: int = 1         # minibatches per pass (split over episodes)
    clip_eps: float = 0.2            # surrogate ratio clip
    vf_coef: float = 0.5             # value-loss weight (critic shares the trunk with the actor)
    vf_clip: float = 0.0             # >0: PPO2-style value clipping around the old value (scaled-reward units)
    gamma: float = 1.0               # 2-step episode, reward only at the end
    gae_lambda: float = 0.95
    ppo_adv_norm: bool = True        # normalise advantages per minibatch
    reward_scale: str = "std"        # critic target units: "std" (R / sd of train R) | "none" (raw days)
    target_kl: float = 0.0           # >0: stop the PPO passes on a batch once approx KL exceeds this


def parse_args(argv=None, cls=PPOCfg):
    p = argparse.ArgumentParser(description=__doc__)
    for f in fields(cls):
        d = f.default if f.default is not MISSING else f.default_factory()
        if isinstance(d, bool):
            p.add_argument(f"--{f.name}", type=_str2bool, default=d)
        elif isinstance(d, list):
            # empty default lists (gc_seeds) are ints
            p.add_argument(f"--{f.name}", nargs="*", type=type(d[0]) if d else int, default=d)
        else:
            p.add_argument(f"--{f.name}", type=type(d), default=d)
    return cls(**vars(p.parse_args(argv)))
