"""Shared configuration + helper functions for the mastitis clustering system."""
import numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture

DATA_PATH = "data/cow_milk_mastitis_dataset_filtered.csv"
SEED = 42
K = 3        # 3 = Healthy / Borderline / Mastitis (matches the research tiers); set 2 for Healthy / Mastitis only
CLUSTER_NAMES = {2: ["Healthy", "Mastitis"], 3: ["Healthy", "Borderline / Watch", "Mastitis"]}[K]

# The four inputs a veterinarian will type in. SCC is in THOUSANDS of cells/mL
# (dataset value 148  ==  148,000 cells/mL  ==  1.48 lakh).
FEATURES = ["Somatic_Cell_Count", "Milk_Temperature", "Milk_pH", "Milk_Conductivity"]
LABELS = {"Somatic_Cell_Count": "SCC (x1000 cells/mL)", "Milk_Temperature": "Milk temperature (°C)",
          "Milk_pH": "Milk pH", "Milk_Conductivity": "Conductivity (mS/cm)"}

# Reference values taken from the pasted research (NMC / IDF 466 / ISO 13366 + conductivity/pH/temp ranges)
RESEARCH = {
    "Somatic_Cell_Count": {"healthy_below": 100, "mastitis_above": 200, "significant_above": 400},
    "Milk_Conductivity":  {"mastitis_above": 5.5},
    "Milk_pH":            {"mastitis_above": 6.8},
    "Milk_Temperature":   {"mastitis_above": 39.2},
}

def load():
    return pd.read_csv(DATA_PATH)

def transform(df):
    """Feature engineering: log10 on SCC (right-skewed), others unchanged."""
    X = df[FEATURES].astype(float).copy()
    X["Somatic_Cell_Count"] = np.log10(X["Somatic_Cell_Count"])
    return X.values

def fit_ordered(X_raw, k=K, seed=SEED):
    """Fit scaler + KMeans, then re-number clusters from least to most 'mastitic'.
    Rank = mean standardized centroid value over all 4 features."""
    sc = StandardScaler().fit(X_raw)
    Xs = sc.transform(X_raw)
    km = KMeans(k, n_init=50, random_state=seed).fit(Xs)
    order = np.argsort(km.cluster_centers_.mean(axis=1))      # raw cluster ids, low->high risk
    centers = km.cluster_centers_[order]
    km.cluster_centers_ = centers                              # re-ordered in place
    km.labels_ = np.argsort(order)[km.labels_]
    return sc, km

def assign(sc, km, X_raw):
    return km.predict(sc.transform(X_raw))

def research_rule(df):
    """Reference label from the research only (no clustering).
    rule A: SCC > 200 (NMC/IDF subclinical cut-off)
    rule B: SCC > 200 AND at least one supporting indicator (EC > 5.5 or pH > 6.8)."""
    r = RESEARCH
    a = df.Somatic_Cell_Count > r["Somatic_Cell_Count"]["mastitis_above"]
    support = (df.Milk_Conductivity > r["Milk_Conductivity"]["mastitis_above"]) | (df.Milk_pH > r["Milk_pH"]["mastitis_above"])
    return a.astype(int).values, (a & support).astype(int).values
