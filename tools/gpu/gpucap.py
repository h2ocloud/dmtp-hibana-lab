"""pytest plugin (-p gpucap): cap this process's CUDA caching allocator (PLAN 8.2 draft-only test while production stays up)."""
import os

import torch


def pytest_configure(config):
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(float(os.environ.get("DMTP_GPU_FRACTION", "0.05")))
