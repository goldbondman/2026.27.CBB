import unittest
from cbb.governance.dev_component_contract import Profile,matchup_probability,expected_matchup,simulate_game,structural_deltas,ats_expected_value
class TestContract(unittest.TestCase):
    def setUp(self):
        self.league=Profile(.19,.29,.35,.51,.34,.12,.72)
        self.strong=Profile(.12,.38,.40,.59,.38,.12,.77)
    def test_neutral_matchup(self):
        self.assertAlmostEqual(matchup_probability(.4,.3,.3),.4)
    def test_offense_defense_monotonic(self):
        self.assertGreater(matchup_probability(.4,.4,.3),matchup_probability(.4,.2,.3))
    def test_profile_validity(self):
        with self.assertRaises(ValueError): Profile(.9,.2,.3,.4,.3,.4,.7)
    def test_seed(self):
        args=(self.strong,self.league,70,1000,234,55,20)
        self.assertEqual(simulate_game(*args),simulate_game(*args))
    def test_asymmetric_output(self):
        r=simulate_game(self.strong,self.league,70,1500,45,55,20)
        self.assertGreater(r["home_score"],r["away_score"])
        self.assertGreater(r["home_blowout"],r["away_blowout"])
        self.assertFalse(r["calibrated"])
    def test_direction(self):
        self.assertGreater(structural_deltas(self.strong,self.league)["home_turnover_avoidance"],0)
    def test_ev(self):
        self.assertAlmostEqual(ats_expected_value(.5,.05,2),.05)
        with self.assertRaises(ValueError):ats_expected_value(.9,.2,2)
if __name__=="__main__":unittest.main()
