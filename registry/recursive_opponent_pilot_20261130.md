# Recursive Opponent Intelligence | REC pilot 2026-11-30
Status: historical exploratory extension, production unchanged. Local pilot identifier REC-PILOT-20261130 (not a canonical registry ticket or experiment ID). Related active question CBB-Q-015 / CBB-PROG-007 / CBB-OBJ-003 (early adaptation); structural rating context CBB-Q-006 / CBB-PROG-003 / CBB-OBJ-002. No reopening of closed questions; registry integration and formal ticket assignment pending governance reconciliation.
Source: NCAAB master spreadsheet 1a9FPD_oVL-ozVagzpuK1J_iQj8ssziIdCtl6JC0EUE8 GAME_INDEX A2:J1701 and A6000:J7799; R060_2025_TEAM_FACTOR_PROFILES A1:B386 used only as D1 name-membership proxy, not team ratings. Normalize lower-case alphanumeric names, require both teams matched and numeric final points, deduplicate game IDs. UTC date batching, November only (2024-11-04–30 and 2025-11-03–29). 1201 and 1189 network games; 577 and 575 scored with both teams at least three earlier games. 364 and 365 teams. Historical reconstruction, not archived point-in-time availability. 2025 membership proxy may introduce selection bias. No market information used. No odds or production champion grading.
Method: each season starts fresh. At every UTC date, use prior dates only; league mean mu = previous games average team points, 72 at cold start. Home-court +/-1.5 per score, neutral zero, applied to both historical scores and predictions. For each team take previous W games (5,10,all). Offense O and defense weakness D initialized zero; repeat O_i=sum(PF_i-mu-D_opp)/(n_i+3), D_i=sum(PA_i-mu-O_opp)/(n_i+3) simultaneously, at depths 1,2,3,4,20. Forecast home score=mu+O_h+D_a+1.5*home; away=mu+O_a+D_h-1.5*home. RAW uses unshrunk mean PF/PA minus mu. LOO uses opponent raw means at target date excluding focal historical game, denominator n+3. ONLINE uses opponent raw means before original date, same shrinkage; missing opponent history uses league mean. No actual possession, roster or market input. W=10 and all identical in this sample, 24 configured runs but 16 distinct model/window implementations. 20 iterations not certified converged. Iterative model uses each game as training observations, not independent evidence per path. Fixed parameters selected for pilot, not fitted or claimed optimal. Raw vs depth1 comparison confounded by shrinkage, so evaluate matched depth1 vs depth4 as incremental recursion.
## Scores (margin MAE, 2024 / 2025)
RAW5 12.2215 / 12.7141
RAW10 12.0125 / 12.4933
G5_1 10.6023 / 11.1692
G5_2 10.4276 / 10.9585
G5_3 10.3713 / 10.8740
G5_4 10.3697 / 10.8644
G5_20 10.3563 / 10.8537
LOO5 10.3865 / 10.9183
ONLINE5 10.5862 / 11.2996
G10_1 10.4763 / 11.0518
G10_2 10.2807 / 10.8400
G10_3 10.2298 / 10.7505
G10_4 10.2193 / 10.7385
G10_20 10.2097 / 10.7256
LOO10 10.2507 / 10.8186
ONLINE10 10.4784 / 11.2179
All-season = 10-game results. G10_20 RMSE 13.0579/13.8869; totals MAE 14.1589/14.5092; individual team score MAE 8.5948/9.1430; winner accuracy 70.0173%/73.9130%; favorite signed margin bias +1.1327/+1.5485 (positive=underestimation). RAW10 total MAE 16.2446/16.5538; winner accuracy 66.5511%/72.0%. G10_2 total MAE 14.0875/14.4688.
Both >=5 prior games: n204/210; RAW10 margin MAE 10.5999/10.8112; G10_4 9.8388/10.2977; LOO10 9.9488/10.3567. Both >=7 n11/9 too small.
Common-opponent simple score-margin differential, adjusted venue: n97/79; MAE 15.0155/14.8291 vs G10_4 on same games 11.0445/10.8840. Reject as standalone in pilot, incremental value untested.
## Decision
Recursion depth four has modest incremental benefit over matched depth1 (0.257 and 0.313 pts); target-date reassessment beats original date raw context with same nominal window and denominator but information availability differs. Expanding beyond 4 yields tiny improvement. Last10/full beats last5 in November, but no true 10-vs-full test. Candidate REC-G4 and REC-LOO10 for further research; no promotion. R062 records 1248 current-season scores through Nov29 but raw score feed absent from verified master; detailed ingestion last verified Nov6. Direct container source downloads DNS blocked. Current season 225 paired champion comparisons, actual champion parity, advanced factors, ROI, confidence intervals, game-level output, current roster profiles, four case replays, full-year replay and prospective evaluation remain pending. No fabricated metrics. Next: recover source, verify coverage and aliases, matched shrinkage ablation, nested walk-forward and date bootstrap, compare identical current games to frozen baselines, pre-market freeze, then realistic price/ROI evaluation.
