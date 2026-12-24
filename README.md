# TrustTriage: explainable AI triage of security alerts

SOC analysts spend much of their day closing false alarms, and they rarely trust an AI that cannot explain itself.
TrustTriage gives every alert a verdict, a probability and its reasons, and **sends every uncertain case to a human**.

### ▶ [Open the live demo](https://sudheer898.github.io/trusttriage/docs/)

> All alerts and sign-ins are **synthetic**. No real SOC data is used.

## Results

Measured on the 4,000 most recent alerts, which the model never saw in training.

| Metric | Result |
| --- | --- |
| Alerts closed with no analyst | 58.3% |
| Attacks that still reach a human | 97.7% |
| Attacks wrongly closed | 12 of 528 |
| Escalations that were real attacks | 93.2% |

The 12 missed attacks are the main limit: a real SOC would review a sample of closed alerts.
Full numbers: [`results/metrics.json`](results/metrics.json).

## How it works

```mermaid
flowchart LR
    A[Alert] --> R{1. Rules}
    R -->|known false alarm| C[Auto-closed]
    R -->|no rule, or a danger sign| M{2. LightGBM + SHAP}
    M -->|below 0.5%| C
    M -->|0.5% to 30%| H[Analyst review]
    M -->|30% and above| E[Escalated]
    H --> F[(3. Analyst verdicts)]
    E --> F
    F -->|next training run| M
```

1. **Rules** close four verified patterns. A malicious hash, a bad IP or related alerts always override them.
2. **The model** scores 17 context features. TreeSHAP values give the top four reasons.
3. **Analyst verdicts** are stored in SQLite and replace the label in the next training run.

A separate module finds **MFA fatigue** and **impossible travel** in raw sign-in logs.

## Run it

```bash
pip install -r requirements.txt
python -m trusttriage.run              # train, evaluate, rebuild the demo data
python -m pytest                       # tests
uvicorn trusttriage.api:app            # local API, docs at /docs
```

The API has no login. Keep it on your own machine.

## Files

| Path | Content |
| --- | --- |
| `trusttriage/data.py` | Synthetic alert generator |
| `trusttriage/rules.py` | Rules and safety override |
| `trusttriage/model.py` | LightGBM, SHAP reasons, decision thresholds |
| `trusttriage/feedback.py` | Analyst verdict storage |
| `trusttriage/identity.py` | Identity attack detection |
| `trusttriage/api.py` | FastAPI service |
| `docs/` | Live demo (GitHub Pages) |

## Limits

- Synthetic data is cleaner than a real SOC, so these scores would drop in production.
- The thresholds are fixed by hand and would need tuning for each SOC.
- False positive and benign positive are often confused with each other; both mean "no attack".

MIT License.
