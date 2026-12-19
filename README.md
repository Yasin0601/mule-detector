# Cross-Bank Mule Network Detection (HACKDAY 2.0, FIN06)

**Live demo:** https://yasin0601-mule-detector-app-hychfj.streamlit.app/

> All data is synthetic. No real accounts or transactions. A flag is a lead for
> human review, not proof of wrongdoing.

## Problem
Fraud money moves through chains of "mule" accounts across banks. Legitimate
high-volume accounts (merchants, payroll) look similar by volume, so simple
rules flag innocent customers.

## Approach
1. **Synthetic data** (`generate_data.py`): 500 accounts, 4 banks, ~4,000
   transactions, 10 legit hubs, 25 planted mules (fan-in with rapid
   pass-through, and 3-account circular flows).
2. **Graph + behaviour features** (`model.py`): degree, flow ratio, burst of
   inbound transfers in 2 hours, hold time before money leaves, and a
   time-aware 3-cycle feature (A->B->C->A within 2 hours).
3. **Model:** Random Forest with 5-fold cross-validation, compared against a
   baseline rule (top 10% by degree).
4. **Dashboard** (`app.py`): adjustable threshold, live metrics, reason codes
   for every flagged account, money-flow graph.

## Results (5-fold CV, threshold 0.30)
| | Precision | Recall | False positives | Legit hubs flagged |
|---|---|---|---|---|
| Baseline (degree rule) | 0.18 | 0.40 | 47 | 10 of 10 |
| Random Forest | 1.00 | 0.88 | 0 | 0 |

Lowering the threshold to 0.15 gives recall 1.00 but 7 false positives.

## Error analysis
The first model missed 9 mules, all in circular rings. Plain cycle counts were
noisy (random cycles occur in normal accounts), so we added a time-aware cycle
feature. It separates ring mules from normal accounts (9 vs 0) and raised
recall from 0.64 to 0.76 at the default cutoff, then 0.88 after threshold tuning.

## Limitations
- Synthetic data with clean planted patterns: real-world scores would be lower.
- The threshold was tuned on the same data used for evaluation, so results are
  optimistic.
- Only 25 mules, so metrics are noisy.
- Real systems need privacy-preserving data sharing between banks and human
  review of every flag.

## Run locally
    pip install -r requirements.txt
    python generate_data.py
    python model.py
    streamlit run app.py