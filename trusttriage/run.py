"""Train, evaluate on the most recent alerts, and export the web demo: python -m trusttriage.run"""
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import classification_report

from . import feedback, identity, model
from .data import LABELS, add_fp_rate, make_alerts

ROOT = Path(__file__).resolve().parent.parent
DB = ROOT / "feedback.db"
CTX = ["hour", "src_ip_reputation", "new_country", "vpn_ip", "failed_logins", "mfa_denies", "bytes_out_mb",
       "parent_process", "vt_detections", "change_ticket_open", "asset_criticality", "user_prior_alerts_30d",
       "related_alerts_24h"]
FRANCE = [("Paris", 48.86, 2.35), ("Lyon", 45.76, 4.84), ("Nantes", 47.22, -1.55), ("Angers", 47.47, -.55),
          ("Lille", 50.63, 3.06), ("Toulouse", 43.6, 1.44), ("Bordeaux", 44.84, -.58)]
VPN = [("Amsterdam (VPN)", 52.37, 4.9), ("Frankfurt (VPN)", 50.11, 8.68)]
WORLD = [("Dubai", 25.2, 55.27), ("Sydney", -33.87, 151.2), ("Lagos", 6.52, 3.38), ("Tokyo", 35.68, 139.69),
         ("New York", 40.71, -74.0), ("Sao Paulo", -23.55, -46.63), ("Toronto", 43.65, -79.38), ("Mumbai", 19.08, 72.88)]


def prepare(test_share=.2):
    d = feedback.apply(DB, make_alerts())
    cut = int(len(d) * (1 - test_share))          # split by time: the test set is always the future
    train, test = d.iloc[:cut], d.iloc[cut:]
    return add_fp_rate(train, train), add_fp_rate(test, train)


def evaluate(test, res):
    attack = (test["label"] == "TruePositive").to_numpy()
    dec = np.array([r["decision"] for r in res])
    closed, esc = dec == "AUTO_CLOSE", dec == "ESCALATE"
    by_rule = np.array([r["layer"] != "model" for r in res])
    rep = classification_report(test["label"], [r["verdict"] for r in res], labels=LABELS, output_dict=True)
    return {"test_alerts": len(test), "labelled_attacks": int(attack.sum()),
            "attacks_auto_closed": int((attack & closed).sum()),
            "attacks_reaching_a_human": round(float((attack & ~closed).sum() / attack.sum()), 4),
            "auto_closed_share": round(float(closed.mean()), 4), "auto_closed_by_rules": int(by_rule.sum()),
            "decisions": {k: int((dec == k).sum()) for k in ("AUTO_CLOSE", "HUMAN_REVIEW", "ESCALATE")},
            "escalation_precision": round(float((attack & esc).sum() / esc.sum()), 4),
            "verdict_report": {k: {a: round(b, 3) for a, b in rep[k].items()} for k in LABELS}}


def export(test, res, metrics, n=400, seed=1):
    r = np.random.default_rng(seed)
    pick = np.sort(r.choice(len(test), n, replace=False))
    rows, alerts = test.to_dict("records"), []
    for i in pick:
        a, x = rows[i], res[i]
        places = VPN if a["vpn_ip"] else WORLD if a["new_country"] else FRANCE
        alerts.append({"id": a["id"], "ts": a["ts"].strftime("%Y-%m-%d %H:%M"), "type": a["type"], "user": a["user"],
                       "role": a["role"], "d": x["decision"], "v": x["verdict"], "p": round(x["p_attack"], 3),
                       "layer": x["layer"], "why": x["why"], "label": a["label"], "ctx": {k: a[k] for k in CTX},
                       "r": x["reasons"], "geo": places[r.integers(len(places))]})
    log = identity.make_signins()
    hits = identity.detect(log)
    ev = log[log.user.isin([h["user"] for h in hits])]
    meta = {"metrics": metrics, "ident": {"det": hits, "n_events": len(log), "n_users": int(log.user.nunique()),
            "events": [{"ts": str(e.ts), "user": e.user, "city": e.city, "event": e.event} for e in ev.itertuples()]}}
    (ROOT / "docs/alerts.json").write_text(json.dumps(alerts))
    (ROOT / "docs/meta.json").write_text(json.dumps(meta))


def main():
    train, test = prepare()
    res = model.triage(model.train(train), test)
    metrics = evaluate(test, res)
    (ROOT / "results/metrics.json").write_text(json.dumps(metrics, indent=2))
    export(test, res, metrics)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
