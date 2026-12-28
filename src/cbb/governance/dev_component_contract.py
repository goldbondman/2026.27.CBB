"""Research-only matchup math; no trained model, ATS selection, or production promotion."""
from dataclasses import dataclass
import math
import random

def bounded(p, lo=1e-6, hi=1-1e-6):
    if not math.isfinite(p) or not 0 <= p <= 1:
        raise ValueError("probability outside [0,1]")
    return min(max(p,lo),hi)

def matchup_probability(offense, defense_allowed, league):
    """Log-odds main effects; neutral opponent restores offensive rate."""
    def logit(p):
        p=bounded(p)
        return math.log(p/(1-p))
    z=logit(offense)+logit(defense_allowed)-logit(league)
    return 1/(1+math.exp(-z))

@dataclass(frozen=True)
class Profile:
    turnover: float
    offensive_rebound: float
    three_share: float
    two_conversion: float
    three_conversion: float
    ft_trip: float
    ft_conversion: float

    def __post_init__(self):
        for p in self.__dict__.values():
            bounded(p)
        if self.turnover+self.ft_trip>1:
            raise ValueError("mutually exclusive initial outcome rates exceed one")
        if self.offensive_rebound>=1:
            raise ValueError("unbounded rebound loop")

def expected_matchup(offense, defense_allowed, league):
    return Profile(**{k:matchup_probability(getattr(offense,k),getattr(defense_allowed,k),getattr(league,k))
                      for k in offense.__dict__})

def simulate_possession(rng, profile):
    """Simplified event tree: turnover, two-shot FT trip, shot, or rebound continuation.
    No and-ones, 1-and-1, technical FTs, game clock, fouls or endgame modeled.
    FT/rebound on missed foul shots omitted; outputs are uncalibrated.
    """
    while True:
        u=rng.random()
        if u<profile.turnover:
            return 0
        if u<profile.turnover+profile.ft_trip:
            return sum(rng.random()<profile.ft_conversion for _ in range(2))
        three=rng.random()<profile.three_share
        if rng.random()<(profile.three_conversion if three else profile.two_conversion):
            return 3 if three else 2
        if rng.random()>=profile.offensive_rebound:
            return 0

def simulate_game(home, away, possessions, draws, seed, collapse_score, blowout_margin):
    """Equal possession count, independent teams; caller supplies hypothetical profiles."""
    if type(possessions) is not int or type(draws) is not int or not 1<=possessions<=200 or not 1<=draws<=100000:
        raise ValueError("invalid simulation size")
    if collapse_score<0 or blowout_margin<=0:
        raise ValueError("invalid event thresholds")
    rng=random.Random(seed)
    scores=[(sum(simulate_possession(rng,home) for _ in range(possessions)),
             sum(simulate_possession(rng,away) for _ in range(possessions))) for _ in range(draws)]
    margins=sorted(h-a for h,a in scores)
    return {"home_score":sum(h for h,a in scores)/draws,"away_score":sum(a for h,a in scores)/draws,
            "home_blowout":sum(m>=blowout_margin for m in margins)/draws,
            "away_blowout":sum(m<=-blowout_margin for m in margins)/draws,
            "home_collapse":sum(h<collapse_score for h,a in scores)/draws,
            "away_collapse":sum(a<collapse_score for h,a in scores)/draws,
            "margin_p10":margins[int(.1*(draws-1))],"margin_p90":margins[int(.9*(draws-1))],
            "calibrated":False}

def structural_deltas(home, away):
    """Descriptive directions, not a learned mismatch score or betting trigger."""
    return {"home_turnover_avoidance":away.turnover-home.turnover,
            "home_rebound_extension":home.offensive_rebound-away.offensive_rebound,
            "home_two_conversion":home.two_conversion-away.two_conversion,
            "home_three_conversion":home.three_conversion-away.three_conversion}

def ats_expected_value(p_cover,p_push,decimal_price):
    """Math only; no validated selection policy or market access."""
    bounded(p_cover);bounded(p_push)
    if p_cover+p_push>1 or not math.isfinite(decimal_price) or decimal_price<=1:
        raise ValueError("invalid probability or decimal price")
    return p_cover*(decimal_price-1)-(1-p_cover-p_push)
