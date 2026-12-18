"""3-candidate cascade (base head 0 + WTA heads 1, 2) with a learned sequential router."""
import os

# deterministic cuBLAS (needed for reproducible GPU runs); must be set before CUDA initialises
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
