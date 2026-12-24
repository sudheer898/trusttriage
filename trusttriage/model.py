"""Layer 2: LightGBM verdict, SHAP reasons and the three-way decision."""
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from . import rules
from .data import CATEGORICAL, FEATURES, LABELS

CLOSE_BELOW, ESCALATE_FROM = 0.005, 0.30
NAMES = {"type": "alert type ({})", "role": "user role ({})", "parent_process": "parent process ({})",
         "hour": "time of day ({}:00)", "weekend": "weekend ({})", "src_ip_reputation": "source IP abuse score ({}/100)",
         "new_country": "login from a new country ({})", "vpn_ip": "corporate VPN IP ({})",
         "failed_logins": "failed logins ({})", "mfa_denies": "MFA push denials ({})",
         "bytes_out_mb": "data sent out ({} MB)", "vt_detections": "VirusTotal detections ({})",
         "change_ticket_open": "open change ticket ({})", "asset_criticality": "asset criticality ({}/3)",
         "user_prior_alerts_30d": "user's alerts in last 30 days ({})",
         "related_alerts_24h": "related alerts in last 24h ({})", "rule_fp_rate": "rule's past false-positive rate ({})"}


def matrix(d):
    x = d[FEATURES].copy()
    for col, values in CATEGORICAL.items():
        x[col] = pd.Categorical(x[col], categories=values)
    return x


def train(d, seed=7):
    m = LGBMClassifier(n_estimators=250, learning_rate=.04, num_leaves=15, min_child_samples=40,
                       subsample=.8, subsample_freq=1, colsample_bytree=.8, random_state=seed,
                       deterministic=True, force_row_wise=True, n_jobs=2, verbose=-1)
    return m.fit(matrix(d), d["label"].map(LABELS.index))


def decide(p):
    return "AUTO_CLOSE" if p < CLOSE_BELOW else "ESCALATE" if p >= ESCALATE_FROM else "HUMAN_REVIEW"


def explain(p, decision):
    if decision == "AUTO_CLOSE":
        return "Model is confident this is noise"
    if decision == "ESCALATE":
        return "Model is confident this is a real attack"
    return (f"Not safe to auto-close (P(attack) {p:.1%} is above 0.5%) and not strong enough "
            "to escalate (below 30%): an analyst decides")


def triage(m, d, top=4):
    """One result per alert: verdict, probability, decision, layer, reason and top SHAP values."""
    x = matrix(d)
    proba = m.predict_proba(x)
    # LightGBM returns exact TreeSHAP values: one block per class, last column = base value.
    shap = m.predict(x, pred_contrib=True).reshape(len(d), 3, len(FEATURES) + 1)[:, 2, :-1]
    out = []
    for i, a in enumerate(d.to_dict("records")):
        p, rule = float(proba[i, 2]), rules.match(a)
        decision = "AUTO_CLOSE" if rule else decide(p)
        order = np.argsort(-np.abs(shap[i]))[:top]
        out.append({"id": a["id"], "decision": decision, "p_attack": p,
                    "verdict": "FalsePositive" if rule else LABELS[int(proba[i].argmax())],
                    "layer": f"rules:{rule[0]}" if rule else "model",
                    "why": rule[1] if rule else explain(p, decision),
                    "reasons": [{"t": NAMES[FEATURES[k]].format(a[FEATURES[k]]), "i": round(float(shap[i, k]), 3)}
                                for k in order]})
    return out
