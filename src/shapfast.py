"""TreeSHAP for sklearn HistGradientBoostingClassifier (binary), via a small C library."""
import ctypes
import os
import subprocess

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
LIB = os.path.join(HERE, "libtreeshap.so")
if not os.path.exists(LIB) or os.path.getmtime(LIB) < os.path.getmtime(os.path.join(HERE, "treeshap.c")):
    subprocess.check_call(["gcc", "-O3", "-march=native", "-shared", "-fPIC", "-o", LIB, os.path.join(HERE, "treeshap.c")])
_lib = ctypes.CDLL(LIB)
_D = ctypes.POINTER(ctypes.c_double)
_I = ctypes.POINTER(ctypes.c_int)
_lib.tree_shap.argtypes = [ctypes.c_int, ctypes.c_int, _D, ctypes.c_int, _I, _D, _D, _D, _I, _I, _I, _I, _I, ctypes.c_int, _D]


def _flatten(model):
    preds = [p[0] for p in model._predictors]
    offs, parts, maxd = [], [], 0
    o = 0
    for p in preds:
        nd = p.nodes
        offs.append(o)
        parts.append(nd)
        o += len(nd)
        maxd = max(maxd, int(nd["depth"].max()))
    nodes = np.concatenate(parts)
    if nodes["is_categorical"].any():
        raise ValueError("categorical splits not supported")
    arrs = dict(
        value=np.ascontiguousarray(nodes["value"], dtype=np.float64),
        count=np.ascontiguousarray(nodes["count"], dtype=np.float64),
        thr=np.ascontiguousarray(nodes["num_threshold"], dtype=np.float64),
        feat=np.ascontiguousarray(nodes["feature_idx"], dtype=np.int32),
        left=np.ascontiguousarray(nodes["left"], dtype=np.int32),
        right=np.ascontiguousarray(nodes["right"], dtype=np.int32),
        mgl=np.ascontiguousarray(nodes["missing_go_to_left"], dtype=np.int32),
        leaf=np.ascontiguousarray(nodes["is_leaf"], dtype=np.int32),
    )
    return np.array(offs, dtype=np.int32), arrs, maxd, preds


def expected_value(model):
    """Baseline + cover-weighted mean leaf value of each tree (raw scale)."""
    ev = float(np.ravel(model._baseline_prediction)[0])
    for p in model._predictors:
        nd = p[0].nodes
        leaves = nd[nd["is_leaf"] == 1]
        ev += float((leaves["value"] * leaves["count"]).sum() / nd["count"][0])
    return ev


def tree_shap(model, X):
    X = np.ascontiguousarray(np.asarray(X, dtype=np.float64))
    n, m = X.shape
    offs, a, maxd, _ = _flatten(model)
    out = np.zeros((n, m), dtype=np.float64)
    c = lambda arr, t: arr.ctypes.data_as(t)
    _lib.tree_shap(n, m, c(X, _D), len(offs), c(offs, _I), c(a["value"], _D), c(a["count"], _D), c(a["thr"], _D),
                   c(a["feat"], _I), c(a["left"], _I), c(a["right"], _I), c(a["mgl"], _I), c(a["leaf"], _I), maxd, c(out, _D))
    return out
