"""STEP 1 - Explore data, choose k, build clusters, validate, make research-paper figures/tables.
Run:  python 01_train_clusters.py"""
import json, warnings, numpy as np, pandas as pd, joblib
import json, warnings, numpy as np, pandas as pd, joblib
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import KFold
from sklearn.metrics import (silhouette_score, davies_bouldin_score, calinski_harabasz_score,
                             adjusted_rand_score, confusion_matrix, cohen_kappa_score)
from common import *
warnings.filterwarnings("ignore")
FIG, TAB, MOD = "outputs/figures/", "outputs/tables/", "outputs/model/"
COL = dict(enumerate(["#2E8B57", "#C0392B"] if K == 2 else ["#2E8B57", "#F0A030", "#C0392B"]))
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
def save(name): plt.tight_layout(); plt.savefig(FIG + name, bbox_inches="tight"); plt.close(); print("  saved", name)

# ---------------------------------------------------------------- 1. LOAD + QUALITY CHECK
print("[1/8] Loading data")
df = load()
print(f"  rows={len(df)}  missing={int(df.isna().sum().sum())}  duplicated Cow_ID={int(df.Cow_ID.duplicated().sum())}")
df[FEATURES + ["Milk_Yield"]].describe().T.round(3).to_csv(TAB + "table1_descriptive_stats.csv")

# ---------------------------------------------------------------- 2. EDA
print("[2/8] EDA figures")
fig, ax = plt.subplots(1, 4, figsize=(15, 3.4))
for a, f in zip(ax, FEATURES):
    a.hist(df[f], bins=40, color="#4C72B0", alpha=.85); a.set_title(LABELS[f]); a.set_ylabel("cows")
    t = RESEARCH[f]
    for key, ls in [("healthy_below", ":"), ("mastitis_above", "--"), ("significant_above", "-.")]:
        if key in t: a.axvline(t[key], color="k", ls=ls, lw=1)
save("fig1_feature_distributions.png")
corr = df[FEATURES + ["Milk_Yield"]].corr()
plt.figure(figsize=(5.6, 4.6)); im = plt.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
plt.xticks(range(5), [c.replace("_", "\n") for c in corr], fontsize=8); plt.yticks(range(5), [c.replace("_", " ") for c in corr], fontsize=8)
for i in range(5):
    for j in range(5): plt.text(j, i, f"{corr.iloc[i,j]:.2f}", ha="center", va="center", fontsize=8)
plt.colorbar(im); plt.title("Correlation matrix"); save("fig2_correlation_matrix.png")
corr.round(3).to_csv(TAB + "table2_correlation.csv")

# ---------------------------------------------------------------- 3. CHOOSE k
print("[3/8] Selecting number of clusters")
X_raw = transform(df); sc0 = StandardScaler().fit(X_raw); Xs0 = sc0.transform(X_raw)
rows = []
for k in range(2, 9):
    km = KMeans(k, n_init=50, random_state=SEED).fit(Xs0)
    rows.append(dict(k=k, inertia=km.inertia_, silhouette=silhouette_score(Xs0, km.labels_),
                     davies_bouldin=davies_bouldin_score(Xs0, km.labels_), calinski_harabasz=calinski_harabasz_score(Xs0, km.labels_),
                     gmm_bic=GaussianMixture(k, n_init=5, random_state=SEED).fit(Xs0).bic(Xs0)))
ksel = pd.DataFrame(rows); ksel.round(3).to_csv(TAB + "table3_k_selection.csv", index=False); print(ksel.round(3).to_string(index=False))
fig, ax = plt.subplots(1, 4, figsize=(15, 3.2))
for a, c, t in zip(ax, ["inertia", "silhouette", "davies_bouldin", "gmm_bic"], ["Elbow (inertia)", "Silhouette (higher=better)", "Davies-Bouldin (lower=better)", "GMM BIC (lower=better)"]):
    a.plot(ksel.k, ksel[c], "o-"); a.axvline(K, color="r", ls="--", lw=1); a.set_title(t); a.set_xlabel("k")
save("fig3_k_selection.png")

# ---------------------------------------------------------------- 4. FINAL MODEL
print(f"[4/8] Fitting final model (k={K})")
sc, km = fit_ordered(X_raw, K); Xs = sc.transform(X_raw); df["Cluster"] = km.labels_
df["Cluster_Name"] = df.Cluster.map(dict(enumerate(CLUSTER_NAMES)))
gmm = GaussianMixture(K, covariance_type="full", means_init=km.cluster_centers_, random_state=SEED).fit(Xs)
df["GMM_Prob_Mastitis"] = gmm.predict_proba(Xs)[:, K-1]
gmm_agree = float((gmm.predict(Xs) == km.labels_).mean())
pca = PCA(2, random_state=SEED).fit(Xs); P = pca.transform(Xs)
int_metrics = dict(silhouette=silhouette_score(Xs, km.labels_), davies_bouldin=davies_bouldin_score(Xs, km.labels_),
                   calinski_harabasz=calinski_harabasz_score(Xs, km.labels_), kmeans_gmm_agreement=gmm_agree,
                   pca_var_explained=pca.explained_variance_ratio_.tolist())
sil2 = silhouette_score(Xs0, KMeans(2, n_init=50, random_state=SEED).fit_predict(Xs0)); int_metrics["silhouette_k2_for_comparison"] = sil2
print("  ", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in int_metrics.items()})

# cluster profile (original units) + healthy-reference stats used for explanations
prof = df.groupby("Cluster_Name")[FEATURES + ["Milk_Yield"]].agg(["mean", "std", "min", "max"]).round(2)
prof = prof.reindex(CLUSTER_NAMES); prof["n_cows"] = df.Cluster_Name.value_counts().reindex(CLUSTER_NAMES).values
prof.to_csv(TAB + "table4_cluster_profiles.csv")
healthy = df[df.Cluster == 0]; ref_stats = {f: (float(np.log10(healthy[f]).mean()), float(np.log10(healthy[f]).std())) if f == "Somatic_Cell_Count"
                                            else (float(healthy[f].mean()), float(healthy[f].std())) for f in FEATURES}

# ---------------------------------------------------------------- 5. FIGURES FOR CLUSTERS
print("[5/8] Cluster figures")
plt.figure(figsize=(6.4, 5))
for c in range(K): m = df.Cluster == c; plt.scatter(P[m, 0], P[m, 1], s=14, alpha=.7, c=COL[c], label=f"{CLUSTER_NAMES[c]} (n={m.sum()})")
cp = pca.transform(km.cluster_centers_); plt.scatter(cp[:, 0], cp[:, 1], marker="X", s=180, c="k", label="Centroids")
plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% var)"); plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% var)")
plt.title("K-Means clusters in PCA space"); plt.legend(); save("fig4_pca_clusters.png")

fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
for c in range(K): m = df.Cluster == c; ax[0].scatter(df.Somatic_Cell_Count[m], df.Milk_Conductivity[m], s=14, alpha=.7, c=COL[c], label=CLUSTER_NAMES[c]); ax[1].scatter(df.Milk_pH[m], df.Milk_Temperature[m], s=14, alpha=.7, c=COL[c])
ax[0].axvline(200, color="k", ls="--", lw=1); ax[0].axhline(5.5, color="k", ls="--", lw=1); ax[0].set_xlabel("SCC (x1000 cells/mL)"); ax[0].set_ylabel("Conductivity (mS/cm)"); ax[0].legend(); ax[0].set_title("SCC vs conductivity (dashed = research cut-offs)")
ax[1].axvline(6.8, color="k", ls="--", lw=1); ax[1].set_xlabel("Milk pH"); ax[1].set_ylabel("Milk temperature (°C)"); ax[1].set_title("pH vs temperature")
save("fig5_scatter_by_cluster.png")

fig, ax = plt.subplots(1, 5, figsize=(16, 3.8))
for a, f in zip(ax, FEATURES + ["Milk_Yield"]):
    bp = a.boxplot([df.loc[df.Cluster == c, f] for c in range(K)], patch_artist=True, showfliers=False); a.set_xticklabels([n.split(" ")[0] for n in CLUSTER_NAMES], fontsize=8)
    for p, c in zip(bp["boxes"], range(K)): p.set_facecolor(COL[c]); p.set_alpha(.75)
    a.set_title(LABELS.get(f, "Milk yield (L/day)"), fontsize=9)
save("fig6_boxplots_by_cluster.png")

cz = pd.DataFrame(km.cluster_centers_, index=CLUSTER_NAMES, columns=[LABELS[f] for f in FEATURES])
plt.figure(figsize=(7, 3)); im = plt.imshow(cz.values, cmap="RdBu_r", vmin=-2, vmax=2, aspect="auto")
plt.xticks(range(4), cz.columns, fontsize=8, rotation=15); plt.yticks(range(K), cz.index)
for i in range(K):
    for j in range(4): plt.text(j, i, f"{cz.values[i,j]:+.2f}", ha="center", va="center", fontsize=9)
plt.colorbar(im, label="standardised centroid"); plt.title("Cluster centroids (z-scores)"); save("fig7_centroid_heatmap.png")

# ---------------------------------------------------------------- 6. VALIDATION
print("[6/8] Validation")
val = {"internal": int_metrics}
# (a) external variable NOT used for clustering: milk yield
groups = [df.loc[df.Cluster == c, "Milk_Yield"] for c in range(K)]
H, p = stats.kruskal(*groups); val["milk_yield_kruskal"] = dict(H=float(H), p=float(p), means=[float(g.mean()) for g in groups])
print(f"  Milk yield by cluster (not used in clustering): means={[round(g.mean(),1) for g in groups]}  Kruskal p={p:.2e}")
# (b) agreement with research-only rules
ruleA, ruleB = research_rule(df); pred_mast = (df.Cluster == K-1).astype(int).values; pred_susp = (df.Cluster >= 1).astype(int).values
def binrep(y, yhat):
    tn, fp, fn, tp = confusion_matrix(y, yhat).ravel()
    return dict(tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp), accuracy=(tp+tn)/len(y), sensitivity=tp/(tp+fn) if tp+fn else None,
                specificity=tn/(tn+fp), precision=tp/(tp+fp) if tp+fp else None, kappa=cohen_kappa_score(y, yhat))
val["vs_ruleA_SCC>200"] = {"cluster=Mastitis": binrep(ruleA, pred_mast), "cluster>=Borderline": binrep(ruleA, pred_susp)}
val["vs_ruleB_SCC>200_plus_support"] = {"cluster=Mastitis": binrep(ruleB, pred_mast), "cluster>=Borderline": binrep(ruleB, pred_susp)}
for k_, v_ in val["vs_ruleB_SCC>200_plus_support"].items(): print(f"  vs ruleB [{k_}]:", {a: (round(b, 3) if isinstance(b, float) else b) for a, b in v_.items()})
for k_, v_ in val["vs_ruleA_SCC>200"].items(): print(f"  vs ruleA [{k_}]:", {a: (round(b, 3) if isinstance(b, float) else b) for a, b in v_.items()})
tier = pd.cut(df.Somatic_Cell_Count, [0, 100, 200, 400, 1e9], labels=["<100", "100-200", "200-400", ">400"])
ct = pd.crosstab(tier, df.Cluster_Name).reindex(columns=CLUSTER_NAMES); ct.to_csv(TAB + "table5_research_SCC_tier_vs_cluster.csv"); print(ct)
plt.figure(figsize=(5.4, 3.8)); im = plt.imshow(ct.values, cmap="Blues"); plt.xticks(range(K), CLUSTER_NAMES, fontsize=8); plt.yticks(range(4), [f"SCC {t}" for t in ct.index])
for i in range(4):
    for j in range(K): plt.text(j, i, ct.values[i, j], ha="center", va="center", color="w" if ct.values[i, j] > ct.values.max()/2 else "k")
plt.title("Research SCC tier vs. learned cluster"); plt.colorbar(im); save("fig8_research_tier_vs_cluster.png")
# (c) stability: bootstrap
rng = np.random.default_rng(SEED); ari_b = []
for _ in range(200):
    idx = rng.integers(0, len(X_raw), len(X_raw)); s_, k_ = fit_ordered(X_raw[idx], K, seed=int(rng.integers(1e6)))
    ari_b.append(adjusted_rand_score(km.labels_, assign(s_, k_, X_raw)))
val["bootstrap_ARI_mean"], val["bootstrap_ARI_ci95"] = float(np.mean(ari_b)), [float(np.percentile(ari_b, 2.5)), float(np.percentile(ari_b, 97.5))]
plt.figure(figsize=(5, 3.4)); plt.hist(ari_b, bins=25, color="#4C72B0"); plt.xlabel("Adjusted Rand Index vs. final model"); plt.ylabel("bootstrap runs"); plt.title("Cluster stability (200 bootstraps)"); save("fig9_bootstrap_stability.png")
# (d) held-out generalisation: 5-fold, fit on train, predict unseen cows, compare with full-data labels
accs, aris = [], []
for tr, te in KFold(5, shuffle=True, random_state=SEED).split(X_raw):
    s_, k_ = fit_ordered(X_raw[tr], K); yp = assign(s_, k_, X_raw[te]); accs.append((yp == km.labels_[te]).mean()); aris.append(adjusted_rand_score(km.labels_[te], yp))
val["cv5_label_agreement_mean"], val["cv5_label_agreement_sd"], val["cv5_ARI_mean"] = float(np.mean(accs)), float(np.std(accs)), float(np.mean(aris))
print(f"  bootstrap ARI={val['bootstrap_ARI_mean']:.3f}  5-fold held-out agreement={val['cv5_label_agreement_mean']:.3f}")

# ---------------------------------------------------------------- 7. SAVE
print("[7/8] Saving model + labelled dataset")
joblib.dump(dict(scaler=sc, kmeans=km, gmm=gmm, pca=pca, ref_stats=ref_stats, profile_centers=cz, features=FEATURES,
                 cluster_names=CLUSTER_NAMES, train_P=P, train_labels=km.labels_, train_df=df[FEATURES + ["Cluster"]]), MOD + "mastitis_cluster_model.joblib")
df.to_csv(TAB + "dataset_with_clusters.csv", index=False)
json.dump(val, open(TAB + "validation_metrics.json", "w"), indent=2)
print("[8/8] Done. See outputs/figures and outputs/tables")
