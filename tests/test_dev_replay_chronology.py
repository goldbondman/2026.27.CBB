import unittest
import pandas as pd
from cbb.ratings.recursive import RecursiveOD
class TestChronology(unittest.TestCase):
    def test_same_date_prior_counts(self):
        source=pd.DataFrame([
            dict(date="2024-11-01",game_id="one",team_id="a",opponent_id="b",ortg=120.,possessions=70.),
            dict(date="2024-11-01",game_id="one",team_id="b",opponent_id="a",ortg=80.,possessions=70.),
            dict(date="2024-11-01",game_id="two",team_id="a",opponent_id="c",ortg=110.,possessions=70.),
            dict(date="2024-11-01",game_id="two",team_id="c",opponent_id="a",ortg=90.,possessions=70.),
            dict(date="2024-11-02",game_id="three",team_id="a",opponent_id="b",ortg=110.,possessions=70.),
            dict(date="2024-11-02",game_id="three",team_id="b",opponent_id="a",ortg=90.,possessions=70.)])
        result=RecursiveOD().run(source)
        self.assertTrue((result[result.date=="2024-11-01"].prior_games==0).all())
        self.assertTrue((result[result.date=="2024-11-01"].prediction==100).all())
        self.assertEqual(result[(result.date=="2024-11-02")&(result.team_id=="a")].prior_games.iloc[0],2)
        pd.testing.assert_frame_equal(result,RecursiveOD().run(source.sample(frac=1,random_state=4)))
if __name__=="__main__":unittest.main()
