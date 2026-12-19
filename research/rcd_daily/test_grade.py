import unittest
from grade_daily import settle,metrics
class TestSettlement(unittest.TestCase):
    def setUp(self):
        self.base=dict(game_id=1,date="2026-12-18",home_id=2,away_id=3,neutral=False,tipoff_utc="2026-12-19T03:00:00Z",freeze_utc="2026-12-19T00:00:00Z")
        self.a=dict(self.base,model="RCD_NETWORK",home_score=80,away_score=70,margin=10,total=150)
        self.b=dict(self.base,model="RCD_COMBINED",home_score=74,away_score=78,margin=-4,total=152)
        self.final={1:dict(self.base,home_score=78,away_score=70)}
        self.m={"scoreboard_through":"2026-12-18"}
    def test_independent(self):
        a,b=settle([self.a,self.b],self.final,self.m)
        self.assertEqual(a["winner_correct"],1);self.assertEqual(b["winner_correct"],0)
        self.assertEqual(a["margin_abs_error"],2);self.assertEqual(b["margin_abs_error"],12)
        self.assertEqual(metrics([a])["margin_mae"],2);self.assertEqual(metrics([b])["margin_mae"],12)
    def test_market(self):
        market={1:dict(game_id=1,home_id=2,away_id=3,source="TEST",observed_utc="2026-12-19T01:00:00Z",home_spread=-8,total=148)}
        a,b=settle([self.a,self.b],self.final,self.m,market)
        self.assertEqual(a["ats_result"],"PUSH");self.assertEqual(b["ats_result"],"PUSH");self.assertEqual(a["ou_result"],"PUSH")
        market[1]["observed_utc"]="2026-12-18T23:00:00Z";self.assertNotIn("ats_result",settle([self.a],self.final,self.m,market)[0])
    def test_pending_and_identity(self):
        self.assertEqual(settle([self.a],{},{"scoreboard_through":"2026-12-17"})[0]["settlement_status"],"PENDING")
        self.final[1]["home_id"]=90;self.assertEqual(settle([self.a],self.final,self.m)[0]["settlement_status"],"IDENTITY_MISMATCH")
if __name__=="__main__":unittest.main()
