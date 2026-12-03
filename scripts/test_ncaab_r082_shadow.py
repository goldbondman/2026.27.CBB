import unittest, datetime as dt
from ncaab_r082_shadow import *
def game(g,day,h,a,hp,ap):
    return {"game_id":g,"date":day,"tipoff_utc":day+"T20:00:00Z","neutral":True,"home":{"id":h,"points":hp,"pace":70},"away":{"id":a,"points":ap,"pace":70},"game_possessions":70,"available_at":day+"T23:00:00Z"}
G=[game(str(i),"2026-11-0"+str(i),1,2,80+i,70) for i in range(1,5)]
T={"game_id":"target","date":"2026-11-07","tipoff_utc":"2026-11-07T20:00:00Z","neutral":True,"home_id":1,"away_id":2}
class Tests(unittest.TestCase):
    def test_shadows(self):
        x=score_target(G,{1,2},T);m=x["models"]
        a,b,c=m["R082_D1_FULL"],m["R082_BLOWOUT_SCALE"],m["R082_TOTAL_L3_25"]
        self.assertAlmostEqual(b["total"],a["total"]);self.assertAlmostEqual(b["home_margin"],SCALE*a["home_margin"])
        self.assertAlmostEqual(c["home_margin"],a["home_margin"])
        self.assertGreater(a["home_margin"],0)
    def test_nond1_filter(self):
        g=G+[game("x","2026-11-05",1,3,150,40)]
        H=history(g,T["date"]);D=filter_d1(H,{1,2})
        self.assertEqual(len(D[1]),4);self.assertNotIn(3,D)
        self.assertEqual(network(D),network(filter_d1(history(G,T["date"]),{1,2})))
    def test_target_day_excluded(self):
        self.assertEqual(score_target(G,{1,2},T),score_target(G+[game("leak",T["date"],1,2,200,10)],{1,2},T))
    def test_cutoff(self):
        self.assertEqual(score_target(G,{1,2},T,utc("2026-11-07T21:00:00Z"),True)["status"],"BLOCKED_POST_TIP_OR_CUTOFF")
        z=[dict(g,available_at=None) for g in G]
        self.assertEqual(score_target(z,{1,2},T,utc("2026-11-07T18:00:00Z"),True)["status"],"BLOCKED_UNKNOWN_HISTORY_VINTAGE")
        self.assertEqual(score_target(G,{1,2},T,utc("2026-11-07T18:00:00Z"),True)["status"],"SHADOW_ONLY")
    def test_no_market_fields(self):
        with self.assertRaises(ValueError):score_target(G,{1,2},dict(T,odds=1),None,False)
    def test_ineligible(self):
        self.assertEqual(score_target(G,{1},T)["status"],"BLOCKED_D1_ELIGIBILITY")
    def test_duplicates(self):
        with self.assertRaises(ValueError):score_target(G+[G[0]],{1,2},T)
    def test_resid(self):
        self.assertIsNone(residual_shadow([70,65],"OMI_OFFENSE",[None,0]))
        self.assertAlmostEqual(residual_shadow([70,65],"OMI_OFFENSE",[COEFS["OMI_OFFENSE"][2]]*2)["home_margin"],5)
if __name__=="__main__":unittest.main()
