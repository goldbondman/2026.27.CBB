# DEV program: implementation and validation gates (2026-12-27)

Infrastructure / governance / data-integrity exception class under repository AGENTS.md.
This branch is an isolated extension, not a new prediction experiment. No sealed-season data
was accessed. Production and verified BranRank remain unchanged.

## Inventory

- Existing repository: 2026.27.CBB; inspected README, AGENTS, frozen R1/R2 config, backtest and sync entry points.
- Existing season 2026 holdout is **sealed**. Do not ingest or test that season through ordinary development. Historical coverage must be aligned to the repository season-end convention and protected evaluator.
- BranRank status service reported snapshot date 2026-12-25, source cutoff 2026-12-23, 2,226 games and durable=false. Do not call it current or replace it with research shadows.
- RCD125-134, RCD115-124 and possession validation archives were located by metadata; their contents and results have not been independently recovered or certified here.

## Dependency order and acceptance gates

| Phase | IDs | Acceptance |
|---|---|---|
| Foundation | DEV-01, DEV-20 | Source adapters, paired team games and reconciled player games, historical availability, immutable raw provenance, coverage against schedules, source freshness, audit receipts. SQLite prototype implemented and fixture-tested; real imports pending. |
| Model restoration | DEV-02, DEV-10 | Recover exact model source/config/input hashes, independently rerun, compare scores against frozen targets, record every run and verify persisted forecasts; freeze scheduler runs once per slate. Receipt prototype implemented; production orchestration and model certification pending. |
| Validation | DEV-14, DEV-17, DEV-15 | Existing question/program/objective lineage, experiment registry, nested chronological evaluation, no sealed access, prospective promotion and human approval. |
| BranRank | DEV-03, DEV-04, DEV-05 | Reproduce validated research, preserve rank-only version, expose separate offense and defense by component and expected matchup opportunities, quantify incremental compounding effects on held-out games. |
| Forecasts | DEV-06, DEV-07, DEV-08 | Possession event probabilities constrained to valid outcomes; player-minute/role scenarios; calibrated asymmetric margin, blowout and offensive collapse probabilities; validate vs frozen baseline. |
| Comparison | DEV-09, DEV-12, DEV-13 | Independent outputs, same fixture identities/cutoffs, residual attribution, matchup-specific weights selected without market information, chronological tests. |
| ATS | DEV-11, DEV-16, DEV-18, DEV-19 | Only after forecast freeze: certified market-side orientation and timestamps, price-aware selection, odds availability, historical and prospective performance, CLV, no-pick state, similar cases as-of forecast. |

## Minimum viable next action

Use existing source synchronization and canonical compiler, not a duplicate data scraper.
Map the staged output explicitly to the following new intake contract; retain original data semantics.
Run reconciliation against schedule and player totals, require documented data availability rather
than silently substituting tipoff or historical download time as actual publication time.
Market data stays in a separate store. The store does not independently certify source timestamps,
complete fixture coverage, current data freshness, or model isolation.

### Prototype usage

From repository root, after installing the package:

```
python -m cbb.governance.dev_integrity --db /private/path/cbb_dev.sqlite ingest --kind team --csv staged_team.csv --source SOURCE_ID --retrieved-at ISO_UTC
python -m cbb.governance.dev_integrity --db /private/path/cbb_dev.sqlite ingest --kind player --csv staged_player.csv --source SOURCE_ID --retrieved-at ISO_UTC
python -m cbb.governance.dev_integrity --db /private/path/cbb_dev.sqlite snapshot --cutoff ISO_UTC --output snapshot.json
python -m cbb.governance.dev_integrity --db /private/path/cbb_dev.sqlite freeze --run-id UNIQUE_ID --model MODEL --model-revision COMMIT --cutoff ISO_UTC --snapshot snapshot.json --config config.yaml --forecasts predictions.csv
python -m cbb.governance.dev_integrity --db /private/path/cbb_dev.sqlite verify --run-id UNIQUE_ID
```

Schemas are the TEAM, PLAYER and FORECAST constants. All IDs are source-mapped strings.
Season is integer season-end year; 2026 is rejected. Completed box scores require timestamped
availability after tipoff and at/before retrieval. Future forecasts must precede tipoff.
Snapshots conservatively exclude all games on the UTC date of the cutoff; confirm the
production slate timezone before integration. Identical raw batches replay without changes;
conflicts reject atomically, with a future explicit correction workflow needed. Player rows
require a known team-game parent. Forecast run IDs cannot be overwritten by this API;
all forecast, config and snapshot bytes are saved with SHA-256 checks. Local SQLite is not
tamper-proof, does not verify trusted time, and has no automatic upstream pull yet.
Raw data and DB are not intended for public Git.

## Production promotion

No promotion until source and schema certification, full fixture coverage, independent replay,
leakage audit, historical performance on a non-sealed chronological evaluation, prespecified
prospective sample, and human review. Evaluate ATS via correctly signed executable lines and
actual prices, push handling, ROI with uncertainty, and CLV. Do not substitute point MAE,
model disagreement, or in-sample ROI for independent evidence. Never retune a forecast
because of market outcomes; market selection is downstream.
