"""Collect every number the paper quotes into results/v2/nums.json (mean, sd and per-seed values)."""
import glob, json, os
import numpy as np
import pandas as pd
RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")


def load(p): return [json.load(open(f)) for f in sorted(glob.glob(f"{RES}/{p}_seed*.json"))]


def agg(runs, get):
    v = np.array([get(r) for r in runs], dtype=float)
    return {"m": float(v.mean()), "s": float(v.std(ddof=1)) if len(v) > 1 else 0.0, "med": float(np.median(v)),
            "min": float(v.min()), "max": float(v.max()), "v": [float(x) for x in v]}


SC = {"native": "S0_native", "refit": "S0_refit", "subsample": "S0_subsample", "schema": "S0_acquirer_schema"}
for p in ["median", "zero", "missing"]:
    SC[f"port_{p}"] = f"S1_port_{p}"; SC[f"merged_{p}"] = f"S2_merged_{p}"; SC[f"mitig_{p}"] = f"S3_mitigated_{p}"


def extract(R):
    N = {"n": len(R), "n_prosper_test": R[0]["n_prosper_test"], "cutoff_A": agg(R, lambda r: r["cutoff_A"])}
    for k, s in SC.items():
        d = {}
        src = (lambda r, s=s: r[s]["prosper"]) if "prosper" in R[0][s] else (lambda r, s=s: r[s])
        for met in ["auc", "brier", "ece", "citl", "slope"]:
            d[met] = agg(R, lambda r, met=met, src=src: src(r)[met])
        if "cutoff" in src(R[0]):
            for met in ["deny_rate", "approved_bad_rate", "denied_bad_rate"]:
                d[f"cut_{met}"] = agg(R, lambda r, met=met, src=src: src(r)["cutoff"][met])
        if "decision_agreement_prosper" in R[0][s]:
            d["dec"] = agg(R, lambda r, s=s: r[s]["decision_agreement_prosper"])
        if "deny_share_check" in R[0][s]:
            d["deny_share"] = agg(R, lambda r, s=s: r[s]["deny_share_check"])
        for m in ["shap", "median", "drop"]:
            if f"{m}_prosper_vs_native" in R[0][s]:
                d[f"{m}_top1"] = agg(R, lambda r, s=s, m=m: r[s][f"{m}_prosper_vs_native"]["top1_same"])
                d[f"{m}_jac"] = agg(R, lambda r, s=s, m=m: r[s][f"{m}_prosper_vs_native"]["jaccard"])
            if f"{m}_prosper_flags" in R[0][s]:
                for f in R[0][s][f"{m}_prosper_flags"]:
                    d[f"{m}_{f}"] = agg(R, lambda r, s=s, m=m, f=f: r[s][f"{m}_prosper_flags"][f])
        if "shap_prosper_flags_unsuppressed" in R[0][s]:
            d["unsupp"] = agg(R, lambda r, s=s: r[s]["shap_prosper_flags_unsuppressed"]["phantom_any"])
        if "lc" in R[0][s]:
            d["lc_auc"] = agg(R, lambda r, s=s: r[s]["lc"]["auc"])
            d["lc_ece"] = agg(R, lambda r, s=s: r[s]["lc"]["ece"])
            d["lc_dec"] = agg(R, lambda r, s=s: r[s]["decision_agreement_lc"])
            for m in ["shap", "median", "drop"]:
                d[f"lc_{m}_top1"] = agg(R, lambda r, s=s, m=m: r[s][f"{m}_lc_vs_pre"]["top1_same"])
                d[f"lc_{m}_jac"] = agg(R, lambda r, s=s, m=m: r[s][f"{m}_lc_vs_pre"]["jaccard"])
        N[k] = d
    N["A_pre"] = {met: agg(R, lambda r, met=met: r["A_pre"][met]) for met in ["auc", "ece"]}
    N["method_agree"] = {k: {"top1": agg(R, lambda r, k=k: r["method_agreement_S0"][k]["top1_same"]),
                             "jac": agg(R, lambda r, k=k: r["method_agreement_S0"][k]["jaccard"])} for k in R[0]["method_agreement_S0"]}
    # concept shares
    cols = {"native": lambda r: r["S0_concepts_shap"]}
    for k in ["port_zero", "port_median", "port_missing", "merged_missing", "merged_zero", "mitig_missing"]:
        cols[k] = (lambda r, s=SC[k]: r[s]["shap_prosper_concepts"])
    allc = sorted({c for r in R for f in cols.values() for c in f(r)})
    N["concepts"] = {k: {c: float(np.mean([f(r).get(c, 0.0) for r in R])) for c in allc} for k, f in cols.items()}
    return N


OUT = {}
for tag in ["main_dr30", "post2009_dr30", "main_dr20", "main_dr40"]:
    R = load(tag)
    if R:
        OUT[tag] = extract(R)
if os.path.exists(f"{RES}/lc_floor.json"):
    F = json.load(open(f"{RES}/lc_floor.json"))
    OUT["lc_floor"] = {"dec": agg(F, lambda r: r["decision_agreement_lc"])}
    for m in ["shap", "median", "drop"]:
        OUT["lc_floor"][f"{m}_top1"] = agg(F, lambda r, m=m: r[m]["top1_same"])
        OUT["lc_floor"][f"{m}_jac"] = agg(F, lambda r, m=m: r[m]["jaccard"])
json.dump(OUT, open(f"{RES}/nums.json", "w"), indent=1)
print("ok", {k: v.get("n") for k, v in OUT.items()})
