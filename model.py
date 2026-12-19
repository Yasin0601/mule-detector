import pandas as pd, numpy as np, networkx as nx
from bisect import bisect_right
from collections import defaultdict
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import precision_score, recall_score, confusion_matrix

acc = pd.read_csv("accounts.csv")
tx = pd.read_csv("transactions.csv", parse_dates=["time"])

# ---------- Graph ----------
G = nx.DiGraph()
G.add_edges_from(zip(tx.src, tx.dst))

def cycles3(a):
    n = 0
    for b in G.successors(a):
        for c in G.successors(b):
            if c != a and G.has_edge(c, a):
                n += 1
    return n

# ---------- Time-aware cycles ----------
edge_times = defaultdict(list)
for s, d, t in zip(tx.src, tx.dst, tx.time):
    edge_times[(s, d)].append(t)

WIN = pd.Timedelta(hours=2)

def has_fast_cycle(a, b, c):
    # a->b, phir b->c, phir c->a, teeno 2 ghante ke andar, time order mein
    for t1 in edge_times[(a, b)]:
        for t2 in edge_times[(b, c)]:
            if not (t1 <= t2 <= t1 + WIN):
                continue
            for t3 in edge_times[(c, a)]:
                if t2 <= t3 <= t1 + WIN:
                    return True
    return False

fast_cnt = defaultdict(int)
for a in G.nodes:
    for b in G.successors(a):
        for c in G.successors(b):
            if c != a and G.has_edge(c, a) and has_fast_cycle(a, b, c):
                for node in (a, b, c):      # cycle ke teeno accounts mark karo
                    fast_cnt[node] += 1

# ---------- Features ----------
rows = []
for a in acc.acc:
    inn = tx[tx.dst == a]
    out = tx[tx.src == a]
    in_t = sorted(inn.time.tolist())

    # max inbound txns jo kisi bhi 2 ghante ki window mein aaye
    mx, j = 0, 0
    for i in range(len(in_t)):
        while in_t[i] - in_t[j] > pd.Timedelta(hours=2):
            j += 1
        mx = max(mx, i - j + 1)

    # paisa aane ke kitni der baad nikla (median, minutes mein)
    gaps = []
    for t in out.time:
        k = bisect_right(in_t, t)
        if k > 0:
            gaps.append((t - in_t[k - 1]).total_seconds() / 60)
    hold = float(np.median(gaps)) if gaps else 99999.0

    in_amt, out_amt = inn.amount.sum(), out.amount.sum()
    rows.append({
        "acc": a,
        "in_deg": inn.src.nunique(),
        "out_deg": out.dst.nunique(),
        "in_cnt": len(inn),
        "out_cnt": len(out),
        "in_amt": in_amt,
        "out_amt": out_amt,
        "flow_ratio": out_amt / (in_amt + 1),
        "max_in_2h": mx,
        "median_hold_min": hold,
        "cycles3": cycles3(a),
        "fast_cycles3": fast_cnt[a],
    })

feat = pd.DataFrame(rows)
feat["deg"] = feat.in_deg + feat.out_deg
feat = feat.merge(acc[["acc", "bank", "type", "label"]], on="acc")
feat.to_csv("features.csv", index=False)

cols = ["in_deg", "out_deg", "in_cnt", "out_cnt", "in_amt", "out_amt",
        "flow_ratio", "max_in_2h", "median_hold_min", "cycles3", "fast_cycles3"]
X, y = feat[cols], feat.label

# ---------- Baseline: top 10% degree wale = suspicious ----------
base_pred = (feat.deg >= feat.deg.quantile(0.90)).astype(int)

# ---------- ML model: Random Forest (5-fold cross validation) ----------
rf = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42)
cv = StratifiedKFold(5, shuffle=True, random_state=42)
ml_pred = cross_val_predict(rf, X, y, cv=cv)

def report(name, pred):
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    print(f"{name:12} precision={precision_score(y, pred):.2f} "
          f"recall={recall_score(y, pred):.2f}  TP={tp} FP={fp} FN={fn}")

report("Baseline", base_pred)
report("RandomForest", ml_pred)

print("Hubs wrongly flagged -> baseline:", int(((feat.type == 'hub') & (base_pred == 1)).sum()),
      "| model:", int(((feat.type == 'hub') & (ml_pred == 1)).sum()))

# ---------- Error analysis: kaunse mules miss hue ----------
feat["pred"] = ml_pred
missed = feat[(feat.label == 1) & (feat.pred == 0)]
print("\nMISSED mules:")
if len(missed):
    print(missed[["acc", "in_cnt", "out_cnt", "flow_ratio", "max_in_2h",
                  "median_hold_min", "cycles3", "fast_cycles3"]].to_string(index=False))
else:
    print("Koi nahi")

# Normal accounts mein kitno ka fast_cycles3 > 0 hai (feature kitna saaf hai)
print("\nfast_cycles3 > 0 -> mules:", int(((feat.label == 1) & (feat.fast_cycles3 > 0)).sum()),
      "| non-mules:", int(((feat.label == 0) & (feat.fast_cycles3 > 0)).sum()))


# ---------- Threshold tuning ----------
proba = cross_val_predict(rf, X, y, cv=cv, method="predict_proba")[:, 1]
print("\nThreshold sweep:")
for th in [0.5, 0.4, 0.3, 0.25, 0.2, 0.15]:
    pred = (proba >= th).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    hubs = int(((feat.type == "hub") & (pred == 1)).sum())
    print(f"th={th:.2f} precision={precision_score(y, pred, zero_division=0):.2f} "
          f"recall={recall_score(y, pred):.2f} TP={tp} FP={fp} FN={fn} hubs_flagged={hubs}")


# ---------- Final scores + reason codes ----------
feat["score"] = proba

def reasons(r):
    out = []
    if r.max_in_2h >= 5:
        out.append(f"{int(r.max_in_2h)} inbound transfers within 2 hours")
    if r.out_cnt > 0 and r.median_hold_min <= 240:
        out.append(f"funds moved out ~{r.median_hold_min:.0f} min after arriving")
    if r.fast_cycles3 > 0:
        out.append("circular flow A->B->C->A completed within 2 hours")
    if r.in_cnt >= 5 and 0.8 <= r.flow_ratio <= 1.3:
        out.append(f"passes through ~{r.flow_ratio*100:.0f}% of incoming money")
    return "; ".join(out) if out else "flagged by model (no single rule dominates)"

feat["reasons"] = feat.apply(reasons, axis=1)
feat.to_csv("scores.csv", index=False)
print("\nscores.csv saved")