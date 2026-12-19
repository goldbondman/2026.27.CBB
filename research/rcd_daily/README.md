# RCD daily shadow + independent grading
- Both fixed-weight RCD_NETWORK and RCD_COMBINED are mandatory columns on report, without replacing R082.
- RCD only runs against source hashes and reconciled historical game coverage from pregame R082 receipt; prior-day data, exact baseline parity, fixed coefficients. No market inputs. 5-minute tipoff buffer. If blocked, show unavailable.
- Preserve earliest valid freeze per game/model/version; compare Network and Combined separately across common games vs D1 Full. No post-tip backfill, no retrospective results enrolled. The December 18 original receipt has 15 RCD games and remains immutable.
- Settlement requires official final, matching game/team/venue/date and arithmetic plus quarantine checks. Optional separate post-freeze/pre-tip market data (UID, home/away IDs, home_spread, total, source, observed_utc) enables ATS/OU win-loss-push with provenance; missing market stays ungraded. No wagering ROI without verified price.
- Score: python rcd_daily.py --stage STAGE --r082 FROZEN_JSON --output NEW_RCD_JSON
- Grade: python grade_daily.py --stage STAGE --registry REGISTRY --output NEW_SETTLEMENT_DIR
- Report: python report_daily.py --stage STAGE --r082 FROZEN_JSON --rcd RCD_JSON --settlement SETTLEMENT/settlement_receipt.json
- No changes to weights, champion, or scheduling cadence. Research shadows only.
