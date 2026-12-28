"""Isolated DEV-01/10/17/20 infrastructure; does not run or promote a model."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from cbb.governance.sealed import assert_unsealed

TEAM = ("game_id", "season", "tipoff_datetime", "available_at", "team_id",
        "opponent_id", "venue", "points", "fgm", "fga", "fg3m", "fg3a",
        "ftm", "fta", "orb", "drb", "tov")
PLAYER = ("game_id", "season", "tipoff_datetime", "available_at", "team_id",
          "player_id", "minutes", "points", "fgm", "fga", "fg3m", "fg3a",
          "ftm", "fta", "orb", "drb", "tov")
FORECAST = ("game_id", "season", "tipoff_datetime", "home_team_id", "away_team_id",
            "home_score", "away_score")

def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()

def canonical(obj: object) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()

def utc(value: str) -> str:
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        raise ValueError("timestamp requires offset")
    return dt.astimezone(timezone.utc).isoformat(timespec="microseconds")

def number(value: str, integer: bool = True) -> int | float:
    n = int(value) if integer else float(value)
    if not math.isfinite(n) or n < 0:
        raise ValueError("invalid nonnegative stat")
    return n

def rows_from(data: bytes, fields: tuple[str, ...]) -> list[dict]:
    reader = csv.DictReader(io.StringIO(data.decode("utf-8-sig")))
    if reader.fieldnames is None or len(reader.fieldnames) != len(fields) or set(reader.fieldnames) != set(fields):
        raise ValueError("exact allowlisted schema required; no market columns")
    rows = list(reader)
    if not rows or any(set(r) != set(fields) or any(v is None or not v.strip() for v in r.values()) for r in rows):
        raise ValueError("empty or malformed input")
    return rows

def normalize_box(row: dict, player: bool) -> dict:
    r = dict(row)
    r["season"] = int(r["season"])
    assert_unsealed([r["season"]])
    for key in ("tipoff_datetime", "available_at"):
        r[key] = utc(r[key])
    if r["available_at"] <= r["tipoff_datetime"]:
        raise ValueError("completed box score must be available after tipoff")
    for key in ("points", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "orb", "drb", "tov"):
        r[key] = number(r[key])
    if not (r["fg3m"] <= r["fgm"] <= r["fga"] and r["fg3m"] <= r["fg3a"] <= r["fga"]
            and r["fgm"] - r["fg3m"] <= r["fga"] - r["fg3a"] and r["ftm"] <= r["fta"]):
        raise ValueError("inconsistent shot counts")
    if r["points"] != 2*r["fgm"] + r["fg3m"] + r["ftm"]:
        raise ValueError("points mismatch")
    if player:
        r["minutes"] = number(r["minutes"], False)
    elif r["venue"] not in {"home", "away", "neutral"} or r["team_id"] == r["opponent_id"]:
        raise ValueError("invalid venue/opponent")
    return r

def connect(path: Path) -> sqlite3.Connection:
    db = sqlite3.connect(path)
    db.execute("PRAGMA foreign_keys=ON")
    db.executescript("""
    CREATE TABLE IF NOT EXISTS intake(
      kind TEXT, digest TEXT, source TEXT NOT NULL, retrieved_at TEXT NOT NULL,
      payload BLOB NOT NULL, rows INTEGER NOT NULL, PRIMARY KEY(kind,digest)
    );
    CREATE TABLE IF NOT EXISTS boxes(
      kind TEXT, game_id TEXT, team_id TEXT, entity_id TEXT, season INTEGER,
      tipoff TEXT, available_at TEXT, digest TEXT, body BLOB NOT NULL,
      PRIMARY KEY(kind,game_id,team_id,entity_id),
      FOREIGN KEY(kind,digest) REFERENCES intake(kind,digest)
    );
    CREATE TABLE IF NOT EXISTS freezes(
      run_id TEXT PRIMARY KEY, receipt BLOB NOT NULL, payload BLOB NOT NULL, snapshot BLOB NOT NULL, config BLOB NOT NULL
    );
    """)
    return db

def ingest(db: sqlite3.Connection, kind: str, data: bytes, source: str, retrieved_at: str) -> dict:
    if kind not in {"team", "player"} or not source.strip():
        raise ValueError("invalid kind or source")
    retrieved_at = utc(retrieved_at)
    digest = sha(data)
    rows = [normalize_box(r, kind == "player") for r in rows_from(data, PLAYER if kind == "player" else TEAM)]
    groups: dict[str, list] = {}
    keys = set()
    for r in rows:
        if r["available_at"] > retrieved_at:
            raise ValueError("availability after retrieval")
        key = (r["game_id"], r["team_id"], r.get("player_id", ""))
        if key in keys:
            raise ValueError("duplicate entity in batch")
        keys.add(key)
        groups.setdefault(r["game_id"], []).append(r)
    if kind == "team":
        for g in groups.values():
            if len(g) != 2:
                raise ValueError("exactly two team rows required per game")
            a, b = g
            if (a["team_id"], a["opponent_id"], a["season"], a["tipoff_datetime"]) != (
                    b["opponent_id"], b["team_id"], b["season"], b["tipoff_datetime"]):
                raise ValueError("team rows disagree")
            if sorted((a["venue"], b["venue"])) not in (["away", "home"], ["neutral", "neutral"]):
                raise ValueError("venue mismatch")
    inserted = 0
    with db:
        replay = db.execute("SELECT 1 FROM intake WHERE kind=? AND digest=?", (kind,digest)).fetchone()
        if replay:
            return {"digest": digest, "inserted": 0, "replay": True}
        db.execute("INSERT INTO intake VALUES(?,?,?,?,?,?)", (kind,digest,source,retrieved_at,data,len(rows)))
        for r in rows:
            key = (kind,r["game_id"],r["team_id"],r.get("player_id",""))
            body = canonical(r)
            previous = db.execute("SELECT body FROM boxes WHERE kind=? AND game_id=? AND team_id=? AND entity_id=?", key).fetchone()
            if previous:
                if previous[0] != body:
                    raise ValueError("conflicting immutable box; quarantine for review")
                continue
            if kind == "player":
                parent = db.execute("SELECT season,tipoff FROM boxes WHERE kind='team' AND game_id=? AND team_id=?", (r["game_id"],r["team_id"])).fetchone()
                if parent != (r["season"],r["tipoff_datetime"]):
                    raise ValueError("missing or inconsistent parent team game")
            db.execute("INSERT INTO boxes VALUES(?,?,?,?,?,?,?,?,?)", (*key,r["season"],r["tipoff_datetime"],r["available_at"],digest,body))
            inserted += 1
    return {"digest":digest,"inserted":inserted,"replay":False}

def snapshot(db: sqlite3.Connection, cutoff: str) -> bytes:
    cutoff = utc(cutoff)
    day_start = cutoff[:10] + "T00:00:00.000000+00:00"
    # Conservative UTC-day exclusion; no game from the cutoff date enters the snapshot.
    items = db.execute("SELECT body FROM boxes WHERE available_at < ? AND tipoff < ? ORDER BY kind,game_id,team_id,entity_id", (cutoff,day_start)).fetchall()
    return canonical([json.loads(body) for (body,) in items])

def freeze(db: sqlite3.Connection, run_id: str, model: str, model_revision: str,
           cutoff: str, data: bytes, config: bytes, forecasts: bytes,
           *, now: str | None = None) -> dict:
    cutoff = utc(cutoff)
    now = utc(now or datetime.now(timezone.utc).isoformat())
    if cutoff > now or not all(x.strip() for x in (run_id,model,model_revision)):
        raise ValueError("invalid run metadata")
    # Only a snapshot independently rebuilt from the canonical store is accepted.
    if data != snapshot(db, cutoff):
        raise ValueError("input snapshot mismatch")
    forecast_rows = rows_from(forecasts, FORECAST)
    seen = set()
    for r in forecast_rows:
        assert_unsealed([int(r["season"])])
        if (utc(r["tipoff_datetime"]) <= now or r["game_id"] in seen or
                r["home_team_id"] == r["away_team_id"]):
            raise ValueError("duplicate, started or invalid fixture")
        seen.add(r["game_id"])
        number(r["home_score"], False)
        number(r["away_score"], False)
    receipt = {"run_id":run_id,"model":model,"model_revision":model_revision,
               "cutoff":cutoff,"frozen_at":now,"snapshot_sha256":sha(data),
               "config_sha256":sha(config),"forecast_sha256":sha(forecasts),
               "games":len(seen),"market_blind_status":"schema_checked_not_model_certified"}
    with db:
        db.execute("INSERT INTO freezes VALUES(?,?,?,?,?)", (run_id,canonical(receipt),forecasts,data,config))
    return verify(db, run_id)

def verify(db: sqlite3.Connection, run_id: str) -> dict:
    row = db.execute("SELECT receipt,payload,snapshot,config FROM freezes WHERE run_id=?", (run_id,)).fetchone()
    if not row:
        raise ValueError("missing freeze")
    receipt = json.loads(row[0])
    for key, value in zip(("forecast_sha256","snapshot_sha256","config_sha256"), row[1:]):
        if receipt[key] != sha(value):
            raise ValueError(f"{key} hash mismatch")
    return receipt

def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--db", type=Path, required=True)
    sub = p.add_subparsers(dest="action", required=True)
    a = sub.add_parser("ingest")
    a.add_argument("--kind", choices=["team","player"], required=True)
    a.add_argument("--csv", type=Path, required=True)
    a.add_argument("--source", required=True)
    a.add_argument("--retrieved-at", required=True)
    s = sub.add_parser("snapshot")
    s.add_argument("--cutoff", required=True)
    s.add_argument("--output", type=Path, required=True)
    f = sub.add_parser("freeze")
    for k in ("run-id","model","model-revision","cutoff"):
        f.add_argument("--"+k, required=True)
    for k in ("snapshot","config","forecasts"):
        f.add_argument("--"+k, type=Path, required=True)
    v = sub.add_parser("verify")
    v.add_argument("--run-id", required=True)
    args = p.parse_args()
    with connect(args.db) as db:
        if args.action == "ingest":
            result = ingest(db,args.kind,args.csv.read_bytes(),args.source,args.retrieved_at)
        elif args.action == "snapshot":
            data = snapshot(db,args.cutoff)
            with args.output.open("xb") as out:
                out.write(data)
            result = {"snapshot_sha256":sha(data),"rows":len(json.loads(data))}
        elif args.action == "freeze":
            result = freeze(db,args.run_id,args.model,args.model_revision,args.cutoff,
                            args.snapshot.read_bytes(),args.config.read_bytes(),args.forecasts.read_bytes())
        else:
            result = verify(db,args.run_id)
    print(json.dumps(result, sort_keys=True))

if __name__ == "__main__":
    main()
