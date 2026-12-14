import os
import glob, json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 9})
R = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results") + "/main_dr30_seed*.json"))]
F = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "fig") + "/"; os.makedirs(F, exist_ok=True)
def m(get): v = np.array([get(r) for r in R]); return v.mean(), v.std(ddof=1)
INK, ACC, GREY, LIGHT = "#1f2a44", "#c2562b", "#8a93a3", "#d9dde4"

# Fig 2: top-1 reason agreement with the pre-transition reason (SHAP), with noise floor
labels = ["Refit\n(floor)", "90% sub-\nsample", "Acquirer\nschema", "Port\n(median)", "Port\n(zero)", "Port\n(missing)", "Merged\n(median)", "Merged\n(zero)", "Merged\n(missing)", "Mitigated\n(missing)"]
keys = ["S0_refit", "S0_subsample", "S0_acquirer_schema", "S1_port_median", "S1_port_zero", "S1_port_missing", "S2_merged_median", "S2_merged_zero", "S2_merged_missing", "S3_mitigated_missing"]
fig, ax = plt.subplots(figsize=(6.6, 2.6))
vals = [m(lambda r, k=k: r[k]["shap_prosper_vs_native"]["top1_same"]) for k in keys]
cols = [GREY, GREY, GREY] + [ACC] * 3 + [INK] * 4
ax.bar(range(len(keys)), [v[0] for v in vals], yerr=[v[1] for v in vals], color=cols, capsize=2)
for i, v in enumerate(vals): ax.text(i, v[0] + v[1] + 0.03, f"{v[0]:.2f}", ha="center", fontsize=8)
ax.set_xticks(range(len(keys))); ax.set_xticklabels(labels, fontsize=7.5)
ax.set_ylim(0, 1); ax.set_ylabel("Same top reason as\npre-transition model")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(F + "fig2_top1.png", dpi=300); plt.close(fig)

# Fig 3: phantom-reason rate by fill policy x reason method
pol = ["median", "zero", "missing"]; meth = ["shap", "median", "drop"]; mname = ["TreeSHAP", "Impute-median", "Drop-one"]
fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.4), sharey=True)
for ax, sc, title in zip(axs, ["S1_port", "S2_merged"], ["Acquirer model ported", "Model retrained on merged data"]):
    M = np.array([[m(lambda r, s=f"{sc}_{p}", mm=mm: r[s][f"{mm}_prosper_flags"]["phantom_any"])[0] for p in pol] for mm in meth])
    Nn = np.array([[m(lambda r, s=f"{sc}_{p}", mm=mm: r[s][f"{mm}_prosper_flags"]["notice_phantom_any"])[0] for p in pol] for mm in meth])
    im = ax.imshow(M, cmap="Oranges", vmin=0, vmax=1)
    for i in range(3):
        for j in range(3): ax.text(j, i, f"{M[i,j]:.0%}\n({Nn[i,j]:.0%})", ha="center", va="center", fontsize=7.5, color="black" if M[i,j] < 0.6 else "white")
    ax.set_xticks(range(3)); ax.set_xticklabels(pol, fontsize=8); ax.set_xlabel("Fill used for the two absent fields", fontsize=8)
    ax.set_yticks(range(3)); ax.set_yticklabels(mname, fontsize=8); ax.set_title(title, fontsize=9)
fig.tight_layout(); fig.savefig(F + "fig4_phantom.png", dpi=300); plt.close(fig)

# Fig 4: reason concept shift (share of denied applicants citing each concept)
cf = pd.DataFrame(json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results") + "/nums.json"))["main_dr30"]["concepts"])
cf = cf.loc[cf[["native", "port_zero", "merged_missing"]].max(axis=1) > 0.05]
order = (cf[["port_zero","merged_missing"]].sub(cf.native, axis=0)).abs().max(axis=1).sort_values(ascending=True).index
cf = cf.loc[order]
fig, ax = plt.subplots(figsize=(6.6, 3.9))
y = np.arange(len(cf)); h = 0.27
ax.barh(y + h, cf.native, h, color=GREY, label="Pre-transition (acquired lender's own model)")
ax.barh(y, cf.port_zero, h, color=ACC, label="Acquirer model ported (fill=zero)")
ax.barh(y - h, cf.merged_missing, h, color=INK, label="Merged retrain (fill=missing)")
ax.set_yticks(y); ax.set_yticklabels(cf.index, fontsize=8); ax.set_xlabel("Share of denied applicants citing the reason (TreeSHAP, top 4)")
ax.legend(fontsize=7.5, loc="lower center", bbox_to_anchor=(0.4, 1.0), ncol=1, frameon=False); ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(F + "fig3_concepts.png", dpi=300); plt.close(fig)

# Fig 1: study design diagram
fig, ax = plt.subplots(figsize=(6.6, 2.6)); ax.axis("off"); ax.set_xlim(0, 10.6); ax.set_ylim(0, 4)
def box(x, y, w, h, t, fc="white", ec=INK, tc="black", fs=7.5):
    ax.add_patch(plt.Rectangle((x, y), w, h, fc=fc, ec=ec, lw=1)); ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs, color=tc, wrap=True)
def arr(x1, y1, x2, y2): ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="->", color=GREY, lw=1))
box(0.1, 2.5, 2.2, 1.2, "Acquirer book\n(Lending Club, 200k)\nschema A", fc=LIGHT)
box(0.1, 0.4, 2.2, 1.2, "Acquired book\n(Prosper, 55k)\nnative schema B", fc=LIGHT)
box(2.85, 0.4, 2.6, 1.2, "Mapping document B→A\n11 exact · 6 redefined\n2 absent (filled)")
arr(2.3, 1.0, 2.85, 1.0)
box(6.0, 2.9, 4.5, 0.8, "S1 Port: acquirer model scores\nthe mapped acquired book", ec=ACC)
box(6.0, 1.95, 4.5, 0.8, "S2 Merge: retrain on A + mapped B")
box(6.0, 1.0, 4.5, 0.8, "S3 Merge + source flag, reason\nsuppression, per-source calibration")
box(6.0, 0.05, 4.5, 0.8, "S0 Pre-transition reference:\nB's own model on its own fields", fc=LIGHT)
arr(5.45, 1.0, 6.0, 3.3); arr(5.45, 1.0, 6.0, 2.35); arr(5.45, 1.0, 6.0, 1.4); arr(2.3, 3.1, 6.0, 3.3); arr(2.3, 3.0, 6.0, 2.35)
arr(2.3, 0.6, 6.0, 0.45)
fig.tight_layout(); fig.savefig(F + "fig1_design.png", dpi=300); plt.close(fig)
print("ok")
