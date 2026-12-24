"""Identity attacks in raw sign-in logs: MFA fatigue and impossible travel."""
from math import asin, cos, radians, sin, sqrt

import numpy as np
import pandas as pd

CITIES = {"Angers": (47.47, -.55), "Paris": (48.86, 2.35), "Lyon": (45.76, 4.84), "Nantes": (47.22, -1.55),
          "Lagos": (6.52, 3.38), "Moscow": (55.76, 37.62)}


def km(a, b):
    (la, lo), (lb, lp) = [tuple(map(radians, CITIES[c])) for c in (a, b)]
    return 6371 * 2 * asin(sqrt(sin((lb - la) / 2) ** 2 + cos(la) * cos(lb) * sin((lp - lo) / 2) ** 2))


def make_signins(seed=3, users=60):
    r, rows, start = np.random.default_rng(seed), [], pd.Timestamp("2026-12-01")
    for u in range(1, users + 1):
        home = r.choice(["Angers", "Paris", "Lyon", "Nantes"])
        for day in range(6):
            rows.append((start + pd.Timedelta(days=day, seconds=int(r.integers(7 * 3600, 19 * 3600))),
                         f"user{u:03d}", "Angers" if u == 12 else home, "mfa_approve"))
    t = start + pd.Timedelta(days=2, hours=2, minutes=10)
    rows += [(t + pd.Timedelta(seconds=40 * k), "user005", "Moscow", "mfa_deny") for k in range(7)]
    rows.append((t + pd.Timedelta(minutes=5), "user005", "Moscow", "mfa_approve"))
    t = start + pd.Timedelta(days=3, hours=20)
    rows += [(t, "user012", "Angers", "mfa_approve"), (t + pd.Timedelta(minutes=40), "user012", "Lagos", "mfa_approve")]
    t = start + pd.Timedelta(days=1, hours=20)      # an honest mistake that must not alert
    rows += [(t + pd.Timedelta(seconds=30 * k), "user020", "Angers", e) for k, e in
             enumerate(["mfa_deny", "mfa_deny", "mfa_approve"])]
    return pd.DataFrame(rows, columns=["ts", "user", "city", "event"]).sort_values("ts", ignore_index=True)


def detect(log, min_denies=5, window_min=10, max_kmh=900):
    found = []
    for user, g in log.groupby("user"):
        ok = g[g.event == "mfa_approve"]
        fatigued = set()
        for e in ok.itertuples():
            n = ((g.event == "mfa_deny") & (g.ts < e.ts) & (g.ts >= e.ts - pd.Timedelta(minutes=window_min))).sum()
            if n >= min_denies:
                fatigued.add(e.ts)
                found.append({"user": user, "timestamp": str(e.ts), "detection": "MFA fatigue", "severity": "High",
                              "detail": f"{n} MFA denials in {window_min} min, then approved from {e.city}"})
        rows = [e for e in ok.itertuples() if e.ts not in fatigued]
        for a, b in zip(rows, rows[1:]):
            d, h = km(a.city, b.city), (b.ts - a.ts).total_seconds() / 3600
            if d > 500 and d / max(h, 1 / 60) > max_kmh:
                found.append({"user": user, "timestamp": str(b.ts), "detection": "Impossible travel", "severity": "High",
                              "detail": f"{a.city} -> {b.city}: {d:,.0f} km in {h * 60:.0f} min"})
    return found
