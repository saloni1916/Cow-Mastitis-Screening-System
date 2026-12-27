# Cow Mastitis Screening System (clustering + explainable report)

## Folder
```
data/                     your CSV
common.py                 settings (K, features, research thresholds) + helper functions
01_train_clusters.py      STEP 1: EDA, choose k, cluster, validate, make all paper figures/tables
02_predict_and_report.py  STEP 2: vet enters 4 values -> cluster + explainable report (HTML + TXT)
outputs/figures/          fig1..fig9 for the paper     outputs/tables/   table1..5 + validation_metrics.json
outputs/model/            saved model                  reports/          generated cow reports
METHODOLOGY.md            methodology text + results + limitations for your paper
```

## Run (step by step)
```bash
pip install -r requirements.txt
python 01_train_clusters.py                  # ~1 min. Creates model, figures, tables
python 02_predict_and_report.py              # interactive: asks Cow ID, SCC, temp, pH, conductivity
# or one line:
python 02_predict_and_report.py --cow C0099 --scc 480 --temp 38.1 --ph 7.05 --ec 6.4
```
Open the generated `reports/report_*.html` in a browser.

**SCC unit:** dataset value 148 = 148,000 cells/mL = 1.48 lakh. Typing 480000 is auto-converted.

## Workflow
1. Load + quality check -> 2. EDA vs research cut-offs -> 3. choose k (elbow, silhouette, Davies-Bouldin, GMM-BIC)
-> 4. log10(SCC) + z-score -> K-Means (+ GMM for probabilities) -> clusters ordered by risk and named
-> 5. validate (internal, milk-yield external check, agreement with research rule, bootstrap, 5-fold)
-> 6. new cow: same transform -> nearest centroid -> report with research comparison, z-scores, confidence.

To switch to 2 clusters (Healthy/Mastitis), set `K = 2` in `common.py` and re-run step 1.
