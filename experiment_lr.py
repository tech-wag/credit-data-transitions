"""Paper 2 experiment: model calibration and adverse-action reason stability when an acquired
lender's book (Prosper) is moved onto the acquirer's schema (Lending Club).

Scenarios on the acquired book's test applicants:
  S0  native     acquired lender's own model on its own (native) fields         [pre-merger reference]
  S1  port       acquirer's model applied to the mapped acquired book
  S2  merged     one model retrained on acquirer + mapped acquired data
  S3  merged+    S2 plus missing-field indicators and a source flag, reasons
                 suppressed for filled fields and the source flag, per-source calibration
Fill policies for the two fields the acquired lender never collected: median, zero, missing.
Reason methods: TreeSHAP, impute-median, drop-one (set to missing).
"""
import json
import warnings
warnings.filterwarnings("ignore")
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split

import data as D
import shapfast

OUT = "/home/claude/paper2/results/v2_lr"
os.makedirs(OUT, exist_ok=True)
os.makedirs(OUT, exist_ok=True)
ABSENT = [f for f, s in D.MAPPING_STATUS.items() if s == "absent"]
REDEFINED = [f for f, s in D.MAPPING_STATUS.items() if s == "redefined"]
DENY_RATE = float(os.environ.get("DENY_RATE", 0.30))
TOPK = 4
N_LC_EVAL = 10000


from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


def hgb(seed):
    """Logistic-regression scorecard stand-in: median imputation, standardisation, L2 logistic regression.
    (Name kept so the rest of the experiment is unchanged.)"""
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(C=1.0, max_iter=2000, random_state=seed))


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def calib(y, p):
    bins = pd.qcut(pd.Series(p).rank(method="first"), 10, labels=False)
    df = pd.DataFrame({"y": y, "p": p, "b": bins})
    g = df.groupby("b").agg(y=("y", "mean"), p=("p", "mean"), n=("y", "size"))
    ece = float((g.n * (g.y - g.p).abs()).sum() / g.n.sum())
    lr = LogisticRegression(C=1e6).fit(logit(p).reshape(-1, 1), y)
    return {"auc": float(roc_auc_score(y, p)), "brier": float(brier_score_loss(y, p)), "ece": ece,
            "citl": float(p.mean() - y.mean()), "slope": float(lr.coef_[0, 0])}


def contributions(model, X, method, medians):
    """Per-feature push toward default (log-odds) for each row; positive = towards denial."""
    X = np.asarray(X, dtype=float)
    if method == "shap":
        # exact (interventional) SHAP for a linear model: coef_j * (z_j - mean z_j); training mean of z is 0
        imp, sc, lr = model.steps[0][1], model.steps[1][1], model.steps[2][1]
        Z = sc.transform(imp.transform(X))
        return Z * lr.coef_[0]
    base = model.decision_function(X)
    out = np.zeros_like(X)
    for j in range(X.shape[1]):
        Xj = X.copy()
        Xj[:, j] = medians[j] if method == "median" else np.nan
        out[:, j] = base - model.decision_function(Xj)
    return out


def reasons(contrib, features, exclude=()):
    """Top-k reason concepts per row: walk features by contribution, keep first k distinct concepts.
    Returns list of (concepts tuple, driving features tuple)."""
    feats = np.array(features)
    res = []
    for row in contrib:
        order = np.argsort(-row)
        cs, fs = [], []
        for j in order:
            if row[j] <= 0 or len(cs) == TOPK:
                break
            f = feats[j]
            if f in exclude:
                continue
            c = D.CONCEPT.get(f, f)
            if c not in cs:
                cs.append(c)
                fs.append(f)
        res.append((tuple(cs), tuple(fs)))
    return res


def concept_freq(rs):
    from collections import Counter
    c = Counter(x for cs, _ in rs for x in cs)
    n = max(len(rs), 1)
    return {k: v / n for k, v in c.items()}


def denied(p, tiebreak=None):
    """Deny exactly the top DENY_RATE share; ties (e.g. after isotonic calibration) broken by the raw score."""
    p = np.asarray(p)
    k = int(np.ceil(DENY_RATE * len(p)))
    tb = np.zeros_like(p) if tiebreak is None else np.asarray(tiebreak)
    order = np.lexsort((tb, p))[::-1]
    d = np.zeros(len(p), dtype=bool)
    d[order[:k]] = True
    return d


def cutoff_stats(p, y, t):
    """Apply a fixed PD cutoff t: deny p >= t."""
    d = p >= t
    return {"deny_rate": float(d.mean()), "approved_bad_rate": float(y[~d].mean()) if (~d).any() else float("nan"),
            "denied_bad_rate": float(y[d].mean()) if d.any() else float("nan")}


def notice_phantom(contrib, feats, rs, phantom, exclude=()):
    """Does the notice change if phantom features are removed? (set of concepts / top concept)"""
    rx = reasons(contrib, feats, set(exclude) | set(phantom))
    anyc = [set(a) != set(b) for (a, _), (b, _) in zip(rs, rx)]
    top = [(a[:1] != b[:1]) for (a, _), (b, _) in zip(rs, rx)]
    return {"notice_phantom_any": float(np.mean(anyc)) if anyc else 0.0, "notice_phantom_top1": float(np.mean(top)) if top else 0.0}


def compare(ref, alt):
    """ref/alt: lists of (concepts, feats) for the same applicants."""
    jac, top1 = [], []
    for (a, _), (b, _) in zip(ref, alt):
        sa, sb = set(a), set(b)
        jac.append(len(sa & sb) / len(sa | sb) if sa | sb else 1.0)
        top1.append(float(len(a) > 0 and len(b) > 0 and a[0] == b[0]))
    return {"jaccard": float(np.mean(jac)), "top1_same": float(np.mean(top1)), "n": len(ref)}


def flags(rs, filled_feats, redefined, extra_phantom=()):
    ph = [any(f in filled_feats or f in extra_phantom for f in fs) for _, fs in rs]
    ph1 = [len(fs) > 0 and (fs[0] in filled_feats or fs[0] in extra_phantom) for _, fs in rs]
    rd = [any(f in redefined for f in fs) for _, fs in rs]
    return {"phantom_any": float(np.mean(ph)), "phantom_top1": float(np.mean(ph1)), "redefined_any": float(np.mean(rd))}


def fill(XA_mapped, policy, medians_A):
    X = XA_mapped.copy()
    for f in ABSENT:
        if policy == "median":
            X[f] = medians_A[f]
        elif policy == "zero":
            X[f] = 0.0
    return X


def run(seed, prosper_mask=None, tag="main"):
    t0 = time.time()
    XA, yA, _ = D.load_lending_club()
    XB, XBA, yB, mB = D.load_prosper()
    if prosper_mask is not None:
        keep = prosper_mask(mB).to_numpy()
        XB, XBA, yB = XB[keep].reset_index(drop=True), XBA[keep].reset_index(drop=True), yB[keep]
    ia_tr, ia_te = train_test_split(np.arange(len(yA)), test_size=0.3, stratify=yA, random_state=seed)
    ib_tr, ib_te = train_test_split(np.arange(len(yB)), test_size=0.3, stratify=yB, random_state=seed)
    ia_ev = np.random.default_rng(seed).choice(ia_te, N_LC_EVAL, replace=False)
    medA = XA.iloc[ia_tr].median()
    res = {"seed": seed, "tag": tag, "deny_rate": DENY_RATE, "n_prosper_test": len(ib_te)}

    # pre-merger models
    MA = hgb(seed).fit(XA.iloc[ia_tr], yA[ia_tr])
    MB = hgb(seed).fit(XB.iloc[ib_tr], yB[ib_tr])
    medB = XB.iloc[ib_tr].median().to_numpy()
    pB0 = MB.predict_proba(XB.iloc[ib_te])[:, 1]
    res["S0_native"] = calib(yB[ib_te], pB0)
    dB0 = denied(pB0)
    pA0 = MA.predict_proba(XA.iloc[ia_ev])[:, 1]
    res["A_pre"] = calib(yA[ia_ev], pA0)
    dA0 = denied(pA0)

    methods = ["shap", "median"]
    R0 = {m: reasons(contributions(MB, XB.iloc[ib_te][dB0], m, medB), D.B_FEATURES) for m in methods}
    RA0 = {m: reasons(contributions(MA, XA.iloc[ia_ev][dA0], m, medA.to_numpy()), D.A_FEATURES) for m in methods}
    res["S0_concepts_shap"] = concept_freq(R0["shap"])
    # noise floors: (a) same training data, another seed (new early-stopping split);
    # (b) a 90% subsample of the training data drawn without replacement, another seed
    tA = float(np.sort(pA0)[::-1][int(np.ceil(DENY_RATE * len(pA0))) - 1])  # acquirer's PD cutoff on its own book
    res["cutoff_A"] = tA
    res["S0_native"]["cutoff"] = cutoff_stats(pB0, yB[ib_te], tA)
    sub = np.random.default_rng(seed + 200).choice(ib_tr, int(0.9 * len(ib_tr)), replace=False)
    for nm, rows, sd in [("S0_refit", ib_tr, seed + 100), ("S0_subsample", sub, seed + 200)]:
        MB2 = hgb(sd).fit(XB.iloc[rows], yB[rows])
        pB2 = MB2.predict_proba(XB.iloc[ib_te])[:, 1]
        d2 = denied(pB2)
        both2 = d2 & dB0
        res[nm] = {"prosper": calib(yB[ib_te], pB2), "decision_agreement_prosper": float(both2.sum() / dB0.sum())}
        for m in methods:
            Rr = reasons(contributions(MB2, XB.iloc[ib_te][both2], m, medB), D.B_FEATURES)
            ref = [r for r, k in zip(R0[m], np.where(dB0)[0]) if both2[k]]
            res[nm][f"{m}_prosper_vs_native"] = compare(ref, Rr)
    # schema effect: the acquired lender's own data, model trained in the acquirer's schema (absent fields missing)
    keepA = [f for f in D.A_FEATURES if f not in ABSENT]
    XBAm = XBA[keepA].copy()
    MBA = hgb(seed).fit(XBAm.iloc[ib_tr], yB[ib_tr])
    pBA = MBA.predict_proba(XBAm.iloc[ib_te])[:, 1]
    dBA = denied(pBA)
    bothA_ = dBA & dB0
    res["S0_acquirer_schema"] = {"prosper": calib(yB[ib_te], pBA), "decision_agreement_prosper": float(bothA_.sum() / dB0.sum())}
    for m in methods:
        Rr = reasons(contributions(MBA, XBAm.iloc[ib_te][bothA_].to_numpy(), m, XBAm.iloc[ib_tr].median().to_numpy()), keepA)
        ref = [r for r, k in zip(R0[m], np.where(dB0)[0]) if bothA_[k]]
        res["S0_acquirer_schema"][f"{m}_prosper_vs_native"] = compare(ref, Rr)
    res["method_agreement_S0"] = {"shap_vs_median": compare(R0["shap"], R0["median"])}

    def evaluate(name, model, XBte, XAev, feats, exclude=(), extra_phantom=(), calibrators=None, med=None):
        rB = model.predict_proba(XBte)[:, 1]
        rA = model.predict_proba(XAev)[:, 1]
        pB, pA = rB, rA
        if calibrators:
            pB = calibrators["B"].predict(rB)
            pA = calibrators["A"].predict(rA)
        out = {"prosper": calib(yB[ib_te], pB), "lc": calib(yA[ia_ev], pA)}
        out["prosper"]["cutoff"] = cutoff_stats(pB, yB[ib_te], tA)
        dB = denied(pB, rB)
        dA = denied(pA, rA)
        out["deny_share_check"] = float(dB.mean())
        out["decision_agreement_prosper"] = float((dB & dB0).sum() / dB0.sum())
        out["decision_agreement_lc"] = float((dA & dA0).sum() / dA0.sum())
        both = dB & dB0
        bothA = dA & dA0
        for m in methods:
            Rb = reasons(contributions(model, XBte[both], m, med), feats, exclude)
            ref = [r for r, k in zip(R0[m], np.where(dB0)[0]) if both[k]]
            out[f"{m}_prosper_vs_native"] = compare(ref, Rb)
            Call = contributions(model, XBte[dB], m, med)
            Rall = reasons(Call, feats, exclude)
            out[f"{m}_prosper_flags"] = flags(Rall, set(ABSENT), set(REDEFINED), extra_phantom)
            out[f"{m}_prosper_flags"].update(notice_phantom(Call, feats, Rall, set(ABSENT) | set(extra_phantom), exclude))
            if m == "shap":
                out["shap_prosper_concepts"] = concept_freq(Rall)
            Ra = reasons(contributions(model, XAev[bothA], m, med), feats, exclude)
            refA = [r for r, k in zip(RA0[m], np.where(dA0)[0]) if bothA[k]]
            out[f"{m}_lc_vs_pre"] = compare(refA, Ra)
        res[name] = out

    for policy in ["median", "zero", "missing"]:
        XBA_f = fill(XBA, policy, medA)
        # S1: acquirer's model ported to the acquired book
        evaluate(f"S1_port_{policy}", MA, XBA_f.iloc[ib_te].to_numpy(), XA.iloc[ia_ev].to_numpy(), D.A_FEATURES,
                 med=medA.to_numpy())
        # S2: retrain on merged data
        Xm = pd.concat([XA.iloc[ia_tr], XBA_f.iloc[ib_tr]], ignore_index=True)
        ym = np.concatenate([yA[ia_tr], yB[ib_tr]])
        M2 = hgb(seed).fit(Xm, ym)
        evaluate(f"S2_merged_{policy}", M2, XBA_f.iloc[ib_te].to_numpy(), XA.iloc[ia_ev].to_numpy(), D.A_FEATURES,
                 med=Xm.median().to_numpy())
        # S3: indicators + source flag, reason suppression, per-source isotonic calibration
        # (the filled-field indicators would equal the source flag exactly, so only the flag is added)
        feats3 = D.A_FEATURES + ["source_acquired"]

        def aug(X, acquired):
            X = X.copy()
            X["source_acquired"] = float(acquired)
            return X[feats3]
        XA3, XB3 = aug(XA, 0), aug(XBA_f, 1)
        X3 = pd.concat([XA3.iloc[ia_tr], XB3.iloc[ib_tr]], ignore_index=True)
        y3 = np.concatenate([yA[ia_tr], yB[ib_tr]])
        src3 = np.concatenate([np.zeros(len(ia_tr)), np.ones(len(ib_tr))])
        M3 = hgb(seed).fit(X3, y3)  # same training data as S2
        # per-source isotonic calibration fitted on 3-fold out-of-fold scores of the training data
        oof = np.zeros(len(y3))
        for k, (tr_, va_) in enumerate(StratifiedKFold(3, shuffle=True, random_state=seed).split(X3, y3 * 2 + src3)):
            oof[va_] = hgb(seed + k + 1).fit(X3.iloc[tr_], y3[tr_]).predict_proba(X3.iloc[va_])[:, 1]
        cal = {"A": IsotonicRegression(out_of_bounds="clip").fit(oof[src3 == 0], y3[src3 == 0]),
               "B": IsotonicRegression(out_of_bounds="clip").fit(oof[src3 == 1], y3[src3 == 1])}
        excl = set(ABSENT) | {"source_acquired"}
        evaluate(f"S3_mitigated_{policy}", M3, XB3.iloc[ib_te].to_numpy(), XA3.iloc[ia_ev].to_numpy(), feats3,
                 exclude=excl, extra_phantom={"source_acquired"}, calibrators=cal, med=X3.median().to_numpy())
        # S3 without suppression: how often would the source flag / filled fields have been cited?
        r3 = M3.predict_proba(XB3.iloc[ib_te])[:, 1]
        Rns = reasons(contributions(M3, XB3.iloc[ib_te].to_numpy()[denied(cal["B"].predict(r3), r3)], "shap", None), feats3)
        res[f"S3_mitigated_{policy}"]["shap_prosper_flags_unsuppressed"] = flags(
            Rns, set(ABSENT), set(REDEFINED), {"source_acquired"})
    res["seconds"] = round(time.time() - t0)
    return res


if __name__ == "__main__":
    seeds = [int(s) for s in sys.argv[1].split(",")] if len(sys.argv) > 1 else [1, 2, 3, 4, 5]
    tag = sys.argv[2] if len(sys.argv) > 2 else "main"
    mask = (lambda m: m.post2009 == 1) if tag == "post2009" else None
    for s in seeds:
        path = f"{OUT}/{tag}_dr{int(DENY_RATE*100)}_seed{s}.json"
        if os.path.exists(path):
            continue
        r = run(s, mask, tag)
        json.dump(r, open(path, "w"), indent=1)
        print(tag, s, r["seconds"], "s", flush=True)
