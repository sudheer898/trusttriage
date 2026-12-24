"""Layer 3: analyst verdicts, stored in SQLite and used as labels in the next training run."""
import sqlite3
from contextlib import closing

from .data import LABELS


def _open(path):
    con = sqlite3.connect(path)
    con.execute("create table if not exists feedback(alert_id text primary key, label text not null)")
    return con


def save(path, alert_id, label):
    if label not in LABELS:
        raise ValueError(f"label must be one of {LABELS}")
    with closing(_open(path)) as con, con:
        con.execute("insert or replace into feedback values(?,?)", (alert_id, label))


def apply(path, d):
    with closing(_open(path)) as con:
        verdicts = dict(con.execute("select alert_id, label from feedback"))
    return d.assign(label=d["id"].map(verdicts).fillna(d["label"]))
