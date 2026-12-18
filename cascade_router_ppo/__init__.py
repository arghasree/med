"""Cascade router trained with actor-critic PPO instead of RLOO.

Everything except the router is reused unchanged from `cascade_router` (data, Stage A/B, out-of-fold builder,
scaler, reward, greedy/exact evaluation, plots). The router is one network with a shared MLP trunk
(depth x width, both flags) and two heads: actor (switch logit) and critic (state value).
"""
import os

# deterministic cuBLAS (needed for reproducible GPU runs); must be set before CUDA initialises
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
