"""Local REST API: uvicorn trusttriage.api:app   (no login: do not expose it to a network)."""
from functools import lru_cache
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from . import feedback, model
from .run import DB, prepare

app = FastAPI(title="TrustTriage")


@lru_cache(1)
def state():
    train, test = prepare()
    return model.train(train), test.set_index("id", drop=False)


class Verdict(BaseModel):
    label: Literal["FalsePositive", "BenignPositive", "TruePositive"]


def _alert(alert_id):
    test = state()[1]
    if alert_id not in test.index:
        raise HTTPException(404, "unknown alert")
    return test.loc[[alert_id]]


@app.get("/alerts/{alert_id}")
def triage(alert_id: str):
    return model.triage(state()[0], _alert(alert_id))[0]


@app.post("/alerts/{alert_id}/feedback")
def give_feedback(alert_id: str, verdict: Verdict):
    _alert(alert_id)
    feedback.save(DB, alert_id, verdict.label)
    return {"saved": True}
