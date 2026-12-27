"""STEP 2 - A veterinarian enters SCC, temperature, pH, conductivity -> cluster assignment + explainable HTML/TXT report.
Interactive :  python 02_predict_and_report.py
Command line:  python 02_predict_and_report.py --cow COW123 --scc 480 --temp 38.1 --ph 7.05 --ec 6.4
SCC unit = thousands of cells/mL (480 = 4.8 lakh = 480,000 cells/mL). If you type 480000 it is converted automatically."""
import argparse, base64, io, datetime, html, numpy as np, pandas as pd, joblib
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import *

M = joblib.load("outputs/model/mastitis_cluster_model.joblib")
sc, km, gmm, pca, ref = M["scaler"], M["kmeans"], M["gmm"], M["pca"], M["ref_stats"]
COL = ["#2E8B57", "#C0392B"] if K == 2 else ["#2E8B57", "#F0A030", "#C0392B"]
ADVICE = {"Healthy": ("NO MASTITIS DETECTED", "Routine monitoring. Re-test at the normal screening interval."),
          "Borderline / Watch": ("BORDERLINE - SUSPECT / WATCH", "Not confirmed. Re-test (SCC or CMT) in 24-48 h, compare the four quarters, check for calving, late lactation, heat stress or teat injury."),
          "Mastitis": ("MASTITIS LIKELY", "Confirm with CMT / quarter-level SCC and milk culture; consult a veterinarian for treatment and isolate the milk per local rules.")}

def clean_inputs(scc, t, ph, ec):
    notes = []
    if scc > 20000: scc, _ = scc / 1000.0, notes.append("SCC looked like cells/mL; converted to thousands of cells/mL.")
    for name, v, lo, hi in [("SCC", scc, 1, 5000), ("Temperature", t, 30, 43), ("pH", ph, 5.5, 8.5), ("Conductivity", ec, 2, 12)]:
        if not lo <= v <= hi: raise ValueError(f"{name}={v} is outside the plausible range {lo}-{hi}. Please re-check the entry.")
    tr = M["train_df"]
    for f, v in zip(FEATURES, [scc, t, ph, ec]):
        if v < tr[f].min() or v > tr[f].max(): notes.append(f"{LABELS[f]} = {v} is outside the training-data range ({tr[f].min()}-{tr[f].max()}); prediction is an extrapolation.")
    return scc, t, ph, ec, notes

def predict(scc, t, ph, ec):
    x = np.array([[np.log10(scc), t, ph, ec]]); xs = sc.transform(x)
    d = np.linalg.norm(km.cluster_centers_ - xs, axis=1); c = int(np.argmin(d))
    pg = gmm.predict_proba(xs)[0]
    z = {f: (xv - ref[f][0]) / ref[f][1] for f, xv in zip(FEATURES, x[0])}            # SD from healthy-cluster mean
    return dict(cluster=c, name=CLUSTER_NAMES[c], dist=d, prob=pg, z=z, xs=xs, pc=pca.transform(xs)[0])

def research_checks(scc, t, ph, ec):
    r = RESEARCH; rows = []
    s = "Healthy (<100)" if scc < 100 else "Watch zone (100-200)" if scc <= 200 else "Subclinical mastitis (200-400)" if scc <= 400 else "Significant infection (>400)"
    rows.append((LABELS["Somatic_Cell_Count"], scc, "<100 healthy; 100-200 watch; >200 mastitis; >400 significant", s, scc > 200))
    rows.append((LABELS["Milk_Conductivity"], ec, "normal 4.0-5.5; mastitis >5.5", "Raised" if ec > 5.5 else "Normal", ec > 5.5))
    rows.append((LABELS["Milk_pH"], ph, "normal 6.5-6.7; mastitis >6.8", "Raised (alkaline)" if ph > 6.8 else "Normal", ph > 6.8))
    rows.append((LABELS["Milk_Temperature"], t, "research: >39.2 = fever (see note)", "Fever range" if t > 39.2 else "Below fever cut-off", t > 39.2))
    return rows

def fig_b64(fig):
    b = io.BytesIO(); fig.savefig(b, format="png", bbox_inches="tight", dpi=120); plt.close(fig); return base64.b64encode(b.getvalue()).decode()

def make_figures(res):
    fig, ax = plt.subplots(figsize=(5.2, 4.2)); P, lab = M["train_P"], M["train_labels"]
    for c in range(K): ax.scatter(P[lab == c, 0], P[lab == c, 1], s=10, alpha=.45, c=COL[c], label=CLUSTER_NAMES[c])
    ax.scatter(*res["pc"], marker="*", s=420, c="k", edgecolor="w", linewidth=1.5, label="THIS COW", zorder=5)
    ax.set_xlabel("PC1"); ax.set_ylabel("PC2"); ax.legend(fontsize=8); ax.set_title("Where this cow sits among the 800 reference cows")
    ax.spines[["top", "right"]].set_visible(False); f1 = fig_b64(fig)
    fig, ax = plt.subplots(figsize=(5.2, 3)); names = [LABELS[f].split(" (")[0] for f in FEATURES]; zs = [res["z"][f] for f in FEATURES]
    ax.barh(names, zs, color=["#C0392B" if v > 2 else "#F0A030" if v > 1 else "#2E8B57" for v in zs]); ax.axvline(0, c="k", lw=.8); ax.axvline(2, c="grey", ls="--", lw=.8)
    ax.set_xlabel("Standard deviations above the healthy-cluster average"); ax.set_title("Which measurements drive the result"); ax.spines[["top", "right"]].set_visible(False); ax.invert_yaxis()
    return f1, fig_b64(fig)

def build(cow, scc, t, ph, ec, notes):
    res = predict(scc, t, ph, ec); title, advice = ADVICE[res["name"]]; checks = research_checks(scc, t, ph, ec)
    n_flags = sum(c[4] for c in checks); agree = "AGREES" if (res["name"] == "Mastitis") == (checks[0][4] and (checks[1][4] or checks[2][4])) else "DIFFERS FROM"
    top = max(res["z"], key=res["z"].get); conf = res["prob"].max() * 100
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    # ---- plain text
    txt = [f"MASTITIS SCREENING REPORT  -  {ts}", f"Cow ID: {cow}", "=" * 60, f"RESULT : {title}", f"Cluster: {res['name']}   (model confidence {conf:.0f}%)", "",
           "INPUT vs RESEARCH REFERENCE", *[f"  {a:26s} {b:>8}  | {c:55s} | {d}" for a, b, c, d, _ in checks], "",
           f"Supporting indicators above research cut-off: {n_flags}/4",
           f"Most deviant measurement: {LABELS[top]} ({res['z'][top]:+.1f} SD from healthy average)",
           f"Cluster result {agree} the research rule (SCC>200 plus raised EC or pH).", "", "RECOMMENDED ACTION", "  " + advice, ""]
    if notes: txt += ["DATA NOTES", *["  - " + n for n in notes], ""]
    txt += ["LIMITATION: screening aid built from unlabeled clusters; not a diagnosis. Confirm with CMT/culture and a veterinarian."]
    # ---- html
    f1, f2 = make_figures(res); colr = COL[res["cluster"]]
    rows = "".join(f"<tr><td>{html.escape(a)}</td><td><b>{b}</b></td><td>{html.escape(c)}</td><td style='color:{'#C0392B' if e else '#2E8B57'}'><b>{html.escape(d)}</b></td></tr>" for a, b, c, d, e in checks)
    probs = "".join(f"<tr><td>{n}</td><td>{p*100:.1f}%</td><td>{d:.2f}</td></tr>" for n, p, d in zip(CLUSTER_NAMES, res["prob"], res["dist"]))
    nt = "".join(f"<li>{html.escape(n)}</li>" for n in notes) or "<li>None</li>"
    page = f"""<!doctype html><html><head><meta charset='utf-8'><title>Mastitis report {html.escape(cow)}</title>
<style>body{{font-family:Segoe UI,Arial;max-width:900px;margin:24px auto;color:#222}}h1{{font-size:22px}}.v{{background:{colr};color:#fff;padding:16px;border-radius:8px;font-size:22px}}
table{{border-collapse:collapse;width:100%;margin:8px 0}}td,th{{border:1px solid #ccc;padding:6px;font-size:14px;text-align:left}}th{{background:#f0f0f0}}img{{max-width:100%}}.g{{display:flex;gap:12px;flex-wrap:wrap}}.w{{background:#fff7e0;border-left:4px solid #F0A030;padding:10px;font-size:13px}}</style></head><body>
<h1>Mastitis Screening Report</h1><p>Cow ID: <b>{html.escape(cow)}</b> &nbsp;|&nbsp; {ts}</p>
<div class='v'>{title}<div style='font-size:14px'>Cluster: {res['name']} &nbsp;|&nbsp; model confidence {conf:.0f}%</div></div>
<h3>Recommended action</h3><p>{advice}</p>
<h3>1. Entered values compared with the research reference</h3><table><tr><th>Measurement</th><th>Value</th><th>Research reference</th><th>Interpretation</th></tr>{rows}</table>
<p>{n_flags} of 4 indicators exceed the research cut-off. Most deviant: <b>{LABELS[top]}</b> ({res['z'][top]:+.1f} SD above healthy average). The cluster result <b>{agree}</b> the research rule (SCC &gt; 200 AND raised conductivity or pH).</p>
<h3>2. Cluster membership</h3><table><tr><th>Cluster</th><th>Probability (GMM)</th><th>Distance to centroid (z-units)</th></tr>{probs}</table>
<div class='g'><img src='data:image/png;base64,{f1}'><img src='data:image/png;base64,{f2}'></div>
<h3>3. Data notes</h3><ul>{nt}</ul>
<div class='w'><b>How to read this.</b> Clusters were learned without disease labels from 800 cows and named using the research thresholds (NMC, IDF Bulletin 466/2013, ISO 13366). Temperature in this dataset (~36 &deg;C) is lower than the 38-39 &deg;C body-temperature values in the research, so the 39.2 &deg;C fever cut-off is shown for information only; the model relies on the temperature distribution of the training data. This is a screening aid, <b>not a diagnosis</b>: confirm with CMT / culture and a veterinarian.</div></body></html>"""
    return "\n".join(txt), page, res

def ask(p, cast=float):
    while True:
        try: return cast(input(p))
        except ValueError: print("  please enter a number")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--cow"); ap.add_argument("--scc", type=float); ap.add_argument("--temp", type=float); ap.add_argument("--ph", type=float); ap.add_argument("--ec", type=float); a = ap.parse_args()
    if None in (a.scc, a.temp, a.ph, a.ec):
        print("Enter milk measurements for one cow"); a.cow = input("Cow ID: ") or "UNKNOWN"
        a.scc = ask("Somatic cell count (x1000 cells/mL, e.g. 250 = 2.5 lakh): "); a.temp = ask("Milk temperature (°C): "); a.ph = ask("Milk pH: "); a.ec = ask("Milk conductivity (mS/cm): ")
    scc, t, ph, ec, notes = clean_inputs(a.scc, a.temp, a.ph, a.ec)
    txt, page, res = build(a.cow or "UNKNOWN", scc, t, ph, ec, notes)
    print("\n" + txt); fn = f"reports/report_{(a.cow or 'UNKNOWN')}_{datetime.datetime.now():%Y%m%d_%H%M%S}"
    open(fn + ".html", "w", encoding="utf-8").write(page); open(fn + ".txt", "w", encoding="utf-8").write(txt); print(f"\nSaved: {fn}.html  (open in browser)  and  {fn}.txt")
