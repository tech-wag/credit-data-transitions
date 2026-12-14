"""Check the C TreeSHAP against brute-force exact path-dependent Shapley values on a small model."""
import itertools, math
import numpy as np
from sklearn.datasets import make_classification
from sklearn.ensemble import HistGradientBoostingClassifier
import shapfast

X, y = make_classification(n_samples=2000, n_features=6, n_informative=4, random_state=0)
X[::17, 2] = np.nan  # exercise missing-value routing
m = HistGradientBoostingClassifier(max_iter=20, max_leaf_nodes=8, random_state=0).fit(X, y)


def cond_exp(tree, x, S):
    """Path-dependent expectation of one tree given features in S known (TreeSHAP's value function)."""
    def rec(i):
        n = tree[i]
        if n["is_leaf"]:
            return n["value"]
        f = n["feature_idx"]
        L, R = n["left"], n["right"]
        if f in S:
            v = x[f]
            go_left = n["missing_go_to_left"] if np.isnan(v) else v <= n["num_threshold"]
            return rec(L if go_left else R)
        cl, cr = tree[L]["count"], tree[R]["count"]
        return (cl * rec(L) + cr * rec(R)) / (cl + cr)
    return rec(0)


def brute(x):
    trees = [p[0].nodes for p in m._predictors]
    d = len(x); phi = np.zeros(d)
    v = lambda S: sum(cond_exp(t, x, S) for t in trees)
    for j in range(d):
        others = [k for k in range(d) if k != j]
        for r in range(d):
            for S in itertools.combinations(others, r):
                w = math.factorial(r) * math.factorial(d - r - 1) / math.factorial(d)
                phi[j] += w * (v(set(S) | {j}) - v(set(S)))
    return phi


Xs = X[:20]
fast = shapfast.tree_shap(m, Xs)
slow = np.array([brute(x) for x in Xs])
print("max |fast - brute| =", float(np.abs(fast - slow).max()))
print("max additivity error =", float(np.abs(fast.sum(1) + shapfast.expected_value(m) - m.decision_function(Xs)).max()))
