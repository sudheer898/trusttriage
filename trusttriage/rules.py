"""Layer 1: close patterns the SOC already verified, with a safety override."""

RULES = [
    ("R1-approved-change", "Admin or service account running an IT tool during an open change ticket",
     lambda a: a["role"] in ("admin", "service_account") and a["parent_process"] == "it_tool"
     and a["change_ticket_open"] == 1),
    ("R2-corporate-vpn", "Impossible travel caused by the corporate VPN egress, clean IP",
     lambda a: a["type"] == "impossible_travel" and a["vpn_ip"] == 1 and a["src_ip_reputation"] < 10),
    ("R3-password-typos", "A few failed logins from a clean, known-country IP (user mistyped password)",
     lambda a: a["type"] == "brute_force" and a["failed_logins"] <= 4 and a["src_ip_reputation"] < 10
     and a["new_country"] == 0),
    ("R4-backup-job", "Service account moving data during business hours from a clean IP (backup job)",
     lambda a: a["type"] == "data_exfiltration" and a["role"] == "service_account"
     and 8 <= a["hour"] <= 18 and a["src_ip_reputation"] < 10),
]


def has_danger_sign(a):
    """A rule may never close an alert that shows any of these."""
    return a["vt_detections"] >= 3 or a["src_ip_reputation"] >= 50 or a["related_alerts_24h"] >= 2


def match(a):
    if has_danger_sign(a):
        return None
    return next(((name, why) for name, why, test in RULES if test(a)), None)
