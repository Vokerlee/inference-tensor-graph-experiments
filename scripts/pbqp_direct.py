"""Direct CPU interface for triangular feedback in a 64 by 576 layer."""

import ctypes
from pathlib import Path
import time

import numpy as np
from numpy.ctypeslib import ndpointer
import torch


class SelectCodes:
    def __init__(self, library, method="tree", threads=4):
        self.method = ("enumerate", "conditional", "tree", "ball").index(method)
        self.threads = threads
        self.choose = ctypes.CDLL(str(Path(library).resolve())).select_quartets
        self.choose.argtypes = [
            ndpointer(np.float64, shape=(576, 576), flags=("C_CONTIGUOUS", "ALIGNED")),
            ndpointer(np.float64, shape=(64, 576), flags=("C_CONTIGUOUS", "ALIGNED")),
            ndpointer(np.float64, shape=(64, 9), flags=("C_CONTIGUOUS", "ALIGNED")),
            ndpointer(np.int32, shape=(64, 576), flags=("C_CONTIGUOUS", "ALIGNED", "WRITEABLE")),
            ctypes.c_int, ctypes.c_int,
        ]
        self.choose.restype = ctypes.c_int

    def __call__(self, program, domain, steps, initial, upper, rhs, passes):
        expected = "block-ball" if self.method == 3 else "block-hybrid"
        if domain != expected or passes != 1:
            raise ValueError(f"the direct interface requires one {expected} pass")
        begin = time.perf_counter_ns()
        matrix = np.ascontiguousarray(upper, dtype=np.float64)
        target = np.ascontiguousarray(rhs, dtype=np.float64)
        scale = np.ascontiguousarray(steps, dtype=np.float64).reshape(64, 9)
        codes = np.array(initial.numpy(), dtype=np.int32, copy=True, order="C").reshape(64, 576)
        if not (np.isfinite(matrix).all() and np.isfinite(target).all()):
            raise ValueError("invalid factor or target")
        updates = self.choose(matrix, target, scale, codes, self.threads, self.method)
        if updates < 0:
            raise ValueError(f"invalid solver request ({updates})")
        result = torch.from_numpy(codes).view_as(initial)
        return result, dict(search_ns=time.perf_counter_ns()-begin, updates=updates)
