"""Synthetic SOC alerts. Every alert is simulated; no real SOC data is used."""
import numpy as np
import pandas as pd

TYPES = ["brute_force", "impossible_travel", "suspicious_script", "data_exfiltration",
         "phishing_click", "malware_hash", "mfa_fatigue"]
ROLES = ["employee", "admin", "contractor", "service_account"]
PARENTS = ["none", "browser", "explorer", "office", "it_tool", "shell"]
LABELS = ["FalsePositive", "BenignPositive", "TruePositive"]
CATEGORICAL = {"type": TYPES, "role": ROLES, "parent_process": PARENTS}
FEATURES = ["type", "role", "parent_process", "hour", "weekend", "src_ip_reputation", "new_country",
            "vpn_ip", "failed_logins", "mfa_denies", "bytes_out_mb", "vt_detections",
            "change_ticket_open", "asset_criticality", "user_prior_alerts_30d",
            "related_alerts_24h", "rule_fp_rate"]


def make_alerts(n=20000, seed=7, label_noise=0.01):
    """Time-ordered alerts. `label_noise` imitates analysts who sometimes mislabel an alert."""
    r = np.random.default_rng(seed)
    cls = r.choice(3, n, p=[.45, .42, .13])
    atk, benign = cls == 2, cls == 1
    stealth = atk & (r.random(n) < .25)          # quiet attacks with weaker signals
    loud = atk & ~stealth
    ts = pd.Timestamp("2026-07-01") + pd.to_timedelta(np.sort(r.integers(0, 153 * 86400, n)), unit="s")
    kind = r.choice(TYPES, n, p=[.24, .16, .15, .12, .13, .11, .09])
    role = r.choice(ROLES, n, p=[.72, .11, .09, .08])
    pick = lambda a, b: np.where(atk, a, b)
    vpn = ((kind == "impossible_travel") & ~atk & (r.random(n) < .6)) | (r.random(n) < .05)
    parent = r.choice(PARENTS, n, p=[.2, .3, .2, .1, .15, .05])
    parent = np.where(loud & np.isin(kind, ["suspicious_script", "malware_hash"]),
                      r.choice(["shell", "office"], n), parent)
    d = pd.DataFrame({
        "id": [f"AL-{i:06d}" for i in range(n)], "ts": ts, "type": kind,
        "user": [f"user{u:03d}" for u in r.integers(1, 400, n)], "role": role, "parent_process": parent,
        "hour": ts.hour, "weekend": (ts.dayofweek >= 5).astype(int),
        "src_ip_reputation": np.clip(np.where(loud, r.normal(60, 22, n), np.where(stealth, r.normal(22, 14, n),
                                     r.exponential(6, n))), 0, 100).astype(int),
        "new_country": (r.random(n) < pick(.5, .05)).astype(int), "vpn_ip": vpn.astype(int),
        "failed_logins": r.poisson(np.where(loud & (kind == "brute_force"), 14, np.where(atk, 4, 2.5))),
        "mfa_denies": r.poisson(np.where(loud & (kind == "mfa_fatigue"), 6, np.where(atk, .9, .5))),
        "bytes_out_mb": np.round(r.lognormal(np.where(atk & (kind == "data_exfiltration"), 6, 2.8), 1), 1),
        "vt_detections": r.poisson(np.where(loud & (kind == "malware_hash"), 18, np.where(atk, 1.8, .3))),
        "change_ticket_open": (r.random(n) < np.where(benign, .3, .06)).astype(int),
        "asset_criticality": r.choice([1, 2, 3], n, p=[.4, .4, .2]),
        "user_prior_alerts_30d": r.poisson(np.where(cls == 0, 4.5, 3)),
        "related_alerts_24h": r.poisson(np.where(loud, 3, np.where(stealth, 1.2, .3))),
    })
    flip = r.random(n) < label_noise
    d["label"] = np.array(LABELS)[np.where(flip, r.integers(0, 3, n), cls)]
    return d


def add_fp_rate(d, history):
    """Past false-positive rate of each alert type, computed on training data only."""
    rate = (history["label"] != "TruePositive").groupby(history["type"]).mean()
    return d.assign(rule_fp_rate=d["type"].map(rate).fillna(rate.mean()).round(3))
