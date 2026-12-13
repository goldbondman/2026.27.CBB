# ATS uncertainty audit | 2026-12-13
Status: exploratory retrospective, zero production weight. Preserve frozen R1/R2 and all existing gates.

Source: NCAAB_MASTER_TEAM_BOX_SCORES_2024_PRESENT, spreadsheet 1a9FPD_oVL-ozVagzpuK1J_iQj8ssziIdCtl6JC0EUE8, R067_ATS_RELIABILITY_LEDGER A1:X218 and METHOD. 214 unique R049 composite IDs, 5 dates (Nov 21,23,27,28,29). 43 close-labelled, 171 indicative snapshots; prices unverified. B0 is archived reference, not certified champion. No independent score verification. B0 edge >=2: 73-68, 51.77%, hypothetical -110 ROI -1.16%.
Disjoint absolute edge bands [2,3),[3,5),[5,8),[8,12),[12,+inf): 21-11,12-25,21-16,9-12,10-4.
REC dispersion bands [0,3),[3,6),[6,+inf): 23-31,22-22,28-15.
Favorite/dog picks: 7-9 / 66-59. Close-labelled subset: 16-12. B0 plus >=5 of 6 REC directions agree (not independently qualified): 36-42.
Illustrative uncertainty score abs(edge)/sqrt(10^2+REC_SD^2), thresholds >=0.2,0.4,0.6,0.8: 66-66,42-39,27-20,17-13. Arbitrary 10-point scale, not learned, not calibrated. Nested thresholds and outcome-visible comparisons are exploratory, never a betting rule. High model dispersion was associated with higher realized cover rate in this sample, not lower; correlated models are not independent estimates.

Operational evidence: TIR1_REFRESH_LOG records only Dec 2, 365 teams. TIRP1_FORECASTS A1:Z8 header only. Git staging manifest on research/data-recovery-20261203 retrieved Dec 13 05:11 UTC, scoreboard through Dec 11: 2155 valid arithmetic pairs, 2 score-conflict games, 3 arithmetic quarantine games, 42556 strict player rows, 3413 complete team-games, 5146 player-team profiles; official D1 membership not certified. Supabase cbbprediction inactive; scheduled task retrieval 404. No exact champion parity or refreshed TIR achieved.

Next experiments (all shadow):
A01 recover executable champion and rerun frozen regression with identical inputs, hashes and model version; materialize verified as-of TIR snapshot from staging.
A02 crosswalk canonical IDs, independently reconcile results and timestamped market quotes; close for grading only, available-at-decision quote for economic evaluation.
A03 fit chronological out-of-fold residual distribution using only pregame data quality, disagreement, roster coverage, maturity, archetype; calibrate margin CDF and push probability; evaluate raw edge against uncertainty score, confidence and coverage.
A04 compare team/player independent forecasts; use expected rotations not realized minutes, regularization and transfer priors. Test divergence signed and unsigned, on common cohort.
A05 compare scoring-path joint denial (rim, three, transition, free throws, second chance), conditional floor, favorite ceiling, correlated residual tails, bench/garbage-time effects; use pregame features only. Compare pooled distribution to conditional before adding complexity.
A06 dynamic ratings, comparable opponents, roster shifts, interaction ablations and conditional model reliability: walk-forward training, date-blocked uncertainty, season transfer and fixed holdout. No universal favorite multiplier or market input into forecasts.
A07 post-freeze ATS layer: market lines and prices only after CDF freeze, calibrated cover and push probabilities; evaluate proper scores, ROI with actual quotes, favorite/dog bias, abstention risk-coverage and no-bet baseline.
A08 append-only prospective ledger, no retroactive fills or tuning. Existing 750 paired games/20 dates minimum review gate, not automatic promotion; require champion parity, independent validation and human approval. No production changes.
