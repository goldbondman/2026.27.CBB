import csv
import io
import sqlite3
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from cbb.governance.dev_integrity import TEAM, PLAYER, FORECAST, connect, ingest, snapshot, freeze, verify
from cbb.governance.sealed import SealedHoldoutAccessError

def csv_bytes(fields, records):
    out = io.StringIO()
    w = csv.DictWriter(out, fieldnames=fields)
    w.writeheader()
    w.writerows(records)
    return out.getvalue().encode()

def team_rows():
    common = dict(game_id="g",season="2025",tipoff_datetime="2025-01-01T12:00:00Z",
                  available_at="2025-01-01T15:00:00Z",points=70,fgm=25,fga=60,
                  fg3m=10,fg3a=25,ftm=10,fta=15,orb=8,drb=20,tov=10)
    return [dict(common,team_id="A",opponent_id="B",venue="home"),
            dict(common,team_id="B",opponent_id="A",venue="away")]

class TestIntegrity(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name)/"test.db"
        self.db = connect(self.path)
        self.addCleanup(self.db.close)
        self.data = csv_bytes(TEAM,team_rows())
        self.retrieved = "2025-01-02T00:00:00Z"
        self.cutoff = "2025-01-03T00:00:00Z"

    def intake(self, data=None, kind="team"):
        return ingest(self.db,kind,data or self.data,"synthetic",self.retrieved)

    def test_idempotent_and_cutoff(self):
        self.assertEqual(self.intake()["inserted"],2)
        self.assertTrue(self.intake()["replay"])
        self.assertEqual(snapshot(self.db,"2025-01-01T15:00:00Z"),b"[]")
        self.assertNotEqual(snapshot(self.db,self.cutoff),b"[]")

    def test_conflict_rolls_back(self):
        self.intake()
        r = team_rows()
        r[0]["tov"] = 11
        with self.assertRaises(ValueError):
            self.intake(csv_bytes(TEAM,r))
        self.assertEqual(self.db.execute("SELECT COUNT(*) FROM intake").fetchone()[0],1)

    def test_sealed(self):
        r = team_rows()
        for a in r: a["season"] = 2026
        with self.assertRaises(SealedHoldoutAccessError):
            self.intake(csv_bytes(TEAM,r))

    def test_market_extra_rejected(self):
        r = team_rows()
        for a in r: a["spread"] = 5
        with self.assertRaises(ValueError):
            self.intake(csv_bytes(TEAM+("spread",),r))

    def test_pair_missing(self):
        with self.assertRaises(ValueError):
            self.intake(csv_bytes(TEAM,team_rows()[:1]))

    def test_player_requires_parent(self):
        p = {k:v for k,v in team_rows()[0].items() if k in PLAYER}
        p.update(player_id="p",minutes=25)
        data = csv_bytes(PLAYER,[p])
        with self.assertRaises(ValueError):
            self.intake(data,"player")
        self.intake()
        self.assertEqual(self.intake(data,"player")["inserted"],1)

    def test_freeze_and_readback(self):
        self.intake()
        f = csv_bytes(FORECAST,[dict(game_id="future",season=2025,
                    tipoff_datetime="2025-01-04T12:00:00Z",home_team_id="A",
                    away_team_id="B",home_score=75,away_score=70)])
        args = ("r","test","v1",self.cutoff,snapshot(self.db,self.cutoff),b"config",f)
        receipt=freeze(self.db,*args,now=self.cutoff)
        with connect(self.path) as other:
            self.assertEqual(verify(other,"r"),receipt)
        with self.assertRaises(sqlite3.IntegrityError):
            freeze(self.db,*args,now=self.cutoff)
        with self.assertRaises(ValueError):
            freeze(self.db,*args,now="2025-01-05T00:00:00Z")

    def test_forecast_tampering(self):
        self.intake()
        f = csv_bytes(FORECAST,[dict(game_id="future",season=2025,
                    tipoff_datetime="2025-01-04T12:00:00Z",home_team_id="A",
                    away_team_id="B",home_score=75,away_score=70)])
        freeze(self.db,"r","test","v1",self.cutoff,snapshot(self.db,self.cutoff),b"config",f,now=self.cutoff)
        self.db.execute("UPDATE freezes SET payload=? WHERE run_id='r'",(b"changed",))
        with self.assertRaises(ValueError):
            verify(self.db,"r")

if __name__ == "__main__":
    unittest.main()
