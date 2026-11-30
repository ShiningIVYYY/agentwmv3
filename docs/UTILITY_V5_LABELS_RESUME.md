# V5 fixed-state label continuation (2026-11-29)

User requested continued collection. Keep Qwen3.5-9B Actor/Reviewer, activation-pce-v2, actual-token NLL and feature contract, Memory, split, selection and 3/5-seed label rules unchanged. No source Episodes are recollected; no Test/fresh Development task reset; no Probe training or Gate deployment in this continuation.

Retain21 Train Help/18 goals,8 Validation Help/7 goals, all80 source pairs,35 complete new-Train label task bundles and40 processed new-Validation tasks. Continue only446 preselected unlabelled states from45 fixed Train tasks. Existing Unknowns remain Unknown. Partial counterfactual states may be recomputed from the sealed source; ALL prior calls, including unfinished branches, stay charged.

Cause of previous stop: du raced the atomic rename of ledger.json.tmp. The new disk scanner tolerates only ENOENT for a disappearing .tmp file, preserves permission/permanent-file errors and the50GiB free floor/90GiB combined run cap. A duplicate CLI entry found before model startup was removed; first preparation outputs were preserved, not overwritten. Regression checks cover that guard.

Four prior model requests have no final journal receipt. Their4080-token maximum and4 calls are charged before allocating residuals. No pending native transfer was observed. Whole V5 actual known cost is56,539,447tokens; historical pre-V5 unknown1890tokens remain in cumulative accounting separately.

New limits:6,263,520tokens,10,349model calls,129,762native transitions,152,584capture bundles; these are minima of original global and32M Train-phase residuals, not new allowances. Renew only a bounded24h wall-time window under the new continue instruction. Use1-2 actually empty cards (user ceiling remains4), advisory leases, no foreign process termination. Fixed per-worker whole-state reservations may defer/mark Unknown additional states; the cap does not guarantee446 reliable labels or positive targets.

Runtime: .venv-qwen35-clean/bin/python scripts/resume_v5_labels.py --run outputs/utility_expansion_v5_labels_resume
Preparation: scripts/resume_v5_labels.py --prepare (already done; DO NOT repeat).
Tests: scripts/test_v5_labels_resume.py
Summary: outputs/utility_expansion_v5_labels_resume/summary.json; progress/error/owned-worker receipts in the same run. Startup is verified separately before background handoff. Inspect only when asked; no continuous monitoring.


Startup verified on GPUs [0, 1]: 102 real completed model requests and 103 actual continuation transitions at snapshot. Strict loading, shared frozen weights, cached activation contract, native prefix/lookahead validation and unchanged method hashes passed. This is only startup validation; no trained Probe or new utility benefit claim. Leave bounded background execution; no continuous monitoring. Evidence: utility_expansion_v5/labels_resume_startup_audit.json.
