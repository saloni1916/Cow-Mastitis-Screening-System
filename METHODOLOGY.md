# Methodology, results and limitations (draft text for the paper)

## 1. Aim
Unsupervised, explainable screening of bovine mastitis from four routinely measurable milk variables: somatic cell count (SCC), temperature, pH and electrical conductivity (EC), with cluster meaning anchored to published thresholds (NMC guidelines; IDF Bulletin 466/2013; ISO 13366 / IDF 148).

## 2. Data
800 cows, one record each (Cow_ID, Day 1-30, SCC, temperature, pH, EC, milk yield). No missing values or duplicates. **There is no mastitis label** (no culture/CMT result), so supervised accuracy cannot be computed. SCC is in thousands of cells/mL. Milk yield is *not* used for clustering; it is kept as an independent external check.

## 3. Pipeline
1. **Pre-processing:** log10(SCC) (right-skewed), z-score all four features.
2. **Choosing k:** elbow, silhouette, Davies-Bouldin, Calinski-Harabasz, GMM-BIC for k = 2..8 (Table 3, Fig 3).
3. **Clustering:** K-Means (50 initialisations, seed 42), k = 3. Clusters are re-numbered by mean standardised centroid, giving Healthy < Borderline/Watch < Mastitis. A Gaussian Mixture initialised at the K-Means centroids supplies membership probabilities.
4. **Naming against research:** cluster centroids compared with SCC tiers (<100 / 100-200 / >200 / >400) and EC>5.5, pH>6.8 (Table 5, Fig 8).
5. **New cow:** same transform, nearest centroid, GMM probability, z-score distance from healthy-cluster mean per variable, side-by-side with research cut-offs.

## 4. Validation design
| Check | What it tests |
|---|---|
| Silhouette, Davies-Bouldin, CH | cluster compactness/separation |
| Milk yield per cluster (Kruskal-Wallis) | external validity: yield is known to fall in mastitis |
| Agreement with research rules A (SCC>200) and B (SCC>200 plus EC>5.5 or pH>6.8) | consistency with the literature |
| 200 bootstrap re-fits (ARI) | stability |
| 5-fold hold-out | do unseen cows get the same cluster |

## 5. Results (this dataset)
- Clusters (Table 4): Healthy n=264 (SCC mean 119, EC 4.71, pH 6.58, yield 20.1); Borderline n=367 (SCC 169, EC 4.67, pH 6.69, yield 20.2); Mastitis n=169 (SCC 598, temp 38.05, pH 7.11, EC 6.78, yield 9.4).
- Mastitis cluster vs rule B: accuracy 99.6%, sensitivity 98.3%, specificity 100%, kappa 0.99. Versus rule A (SCC>200 only): sensitivity 73.8%, specificity 100% - the 60 missed cows have SCC 200-274 with normal EC/pH, and the model places them in Borderline (Fig 8).
- Yield by cluster 20.1 / 20.2 / 9.4 L; Kruskal-Wallis p ~ 1e-86.
- Stability: bootstrap ARI mean 0.66 (95% interval 0.33-0.97); 5-fold hold-out label agreement 90.4% +/- 7.0%.
- Internal: silhouette 0.31 (k=3) vs 0.74 (k=2).

## 6. Honest limitations (put these in the paper)
1. **The data has two strong groups, not three.** k=2 gives silhouette 0.74; k=3 drops to 0.31. The Mastitis cluster is very well separated; the split between Healthy and Borderline is weak (similar yield, overlapping EC) and is the source of the low bootstrap ARI. Defensible framing: "mastitis vs non-mastitis is robust; the borderline tier is a soft, SCC-driven watch zone." Setting K=2 is one line in `common.py`.
2. **No ground truth.** Agreement with rule B is partly circular: SCC/EC/pH drive both the clusters and the rule. Treat it as consistency, not accuracy. Proper validation needs milk culture / PCR or CMT labels for at least a subset of cows.
3. **Temperature scale.** Dataset temperature (~36 C healthy, ~38 C mastitis) is below the research body-temperature values (38-39 C), so the 39.2 C fever cut-off never triggers and is shown for information only. Clarify how temperature was measured (sensor, cooled milk).
4. Strong collinearity (r ~ 0.83-0.87 between SCC, temp, pH, EC) means the variables add little independent information; the data look simulated/clean, so real-farm performance will likely be lower.
5. One record per cow: no repeated measures, no quarter-level data, no breed/parity/stage-of-lactation adjustment (calving and late lactation raise SCC without infection).
6. Screening aid, not a diagnosis.

## 7. Source checking
The pasted research gave titles, not URLs, so the cited sources (NMC; IDF Bulletin 466/2013; ISO 13366-2 / IDF 148-2; AHDB SCC guide; PMC10384197; PMC6048081) must be read and cited directly. In particular confirm the EC (>5.5 mS/cm), pH (>6.8) and temperature cut-offs in a primary paper; the pasted text states them without a specific citation.

## 8. Figures/tables map
Fig1 distributions with cut-offs; Fig2 correlation; Fig3 k selection; Fig4 PCA clusters; Fig5 SCC-EC and pH-temp scatter; Fig6 boxplots; Fig7 centroid heatmap; Fig8 research tier vs cluster; Fig9 bootstrap stability. Tables 1-5 and validation_metrics.json in outputs/tables.
