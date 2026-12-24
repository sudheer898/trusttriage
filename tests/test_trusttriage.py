import pytest
from fastapi.testclient import TestClient

from trusttriage import api, feedback, identity, model, rules
from trusttriage.data import make_alerts

TYPO = {"type": "brute_force", "role": "employee", "parent_process": "none", "hour": 10, "failed_logins": 2,
        "src_ip_reputation": 1, "new_country": 0, "vpn_ip": 0, "vt_detections": 0, "related_alerts_24h": 0,
        "change_ticket_open": 0}


def test_rule_closes_known_false_alarm():
    assert rules.match(TYPO)[0] == "R3-password-typos"


@pytest.mark.parametrize("sign", [{"vt_detections": 5}, {"src_ip_reputation": 80}, {"related_alerts_24h": 3}])
def test_danger_sign_overrides_rules(sign):
    assert rules.match(TYPO | sign) is None


def test_thresholds_send_uncertain_alerts_to_a_human():
    assert [model.decide(p) for p in (.004, .005, .29, .30)] == ["AUTO_CLOSE", "HUMAN_REVIEW", "HUMAN_REVIEW", "ESCALATE"]


def test_identity_finds_planted_attacks_only():
    assert {(h["user"], h["detection"]) for h in identity.detect(identity.make_signins())} == {
        ("user005", "MFA fatigue"), ("user012", "Impossible travel")}


def test_feedback_changes_training_label(tmp_path):
    d = make_alerts(50)
    feedback.save(tmp_path / "f.db", "AL-000003", "TruePositive")
    assert feedback.apply(tmp_path / "f.db", d).set_index("id").label["AL-000003"] == "TruePositive"
    with pytest.raises(ValueError):
        feedback.save(tmp_path / "f.db", "AL-000003", "maybe")


def test_api(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "DB", tmp_path / "f.db")
    c = TestClient(api.app)
    body = c.get("/alerts/AL-019000").json()
    assert body["decision"] in ("AUTO_CLOSE", "HUMAN_REVIEW", "ESCALATE") and len(body["reasons"]) == 4
    assert c.post("/alerts/AL-019000/feedback", json={"label": "TruePositive"}).json() == {"saved": True}
    assert c.post("/alerts/AL-019000/feedback", json={"label": "x"}).status_code == 422
    assert c.get("/alerts/nope").status_code == 404
