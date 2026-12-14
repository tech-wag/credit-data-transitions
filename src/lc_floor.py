"""Noise floor for the acquirer's own applicants: refit the acquirer model with another seed and compare reasons."""
import os
import json, warnings
warnings.filterwarnings("ignore")
import numpy as np
from sklearn.model_selection import train_test_split
import data as D
import experiment as E
XA, yA, _ = D.load_lending_club()
out = []
for seed in [1, 2, 3, 4, 5]:
    ia_tr, ia_te = train_test_split(np.arange(len(yA)), test_size=0.3, stratify=yA, random_state=seed)
    ia_ev = np.random.default_rng(seed).choice(ia_te, E.N_LC_EVAL, replace=False)
    med = XA.iloc[ia_tr].median().to_numpy()
    MA = E.hgb(seed).fit(XA.iloc[ia_tr], yA[ia_tr])
    MA2 = E.hgb(seed + 100).fit(XA.iloc[ia_tr], yA[ia_tr])  # same data, another seed
    p0, p2 = MA.predict_proba(XA.iloc[ia_ev])[:, 1], MA2.predict_proba(XA.iloc[ia_ev])[:, 1]
    d0, d2 = E.denied(p0), E.denied(p2)
    both = d0 & d2
    r = {"seed": seed, "decision_agreement_lc": float(both.sum() / d0.sum())}
    for m in ["shap", "median", "drop"]:
        R0 = E.reasons(E.contributions(MA, XA.iloc[ia_ev][both].to_numpy(), m, med), D.A_FEATURES)
        R2 = E.reasons(E.contributions(MA2, XA.iloc[ia_ev][both].to_numpy(), m, med), D.A_FEATURES)
        r[m] = E.compare(R0, R2)
    out.append(r); print(r, flush=True)
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "lc_floor.json"), "w"), indent=1)
