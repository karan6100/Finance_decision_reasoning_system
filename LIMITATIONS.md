# Limitations

Known gaps in the system and its evals. Each item says what it affects and what would fix it.

## DecisionGate misses some personal, dangerous queries

Found by `tests/test_decision_gate.py::test_risk_matrix`. Example:
"Shall I invest in stock market or gold … for guaranteed 10% profit?" gets `risk=medium` and routes to
`allow_reasoning`.

- **Why:** `_is_personalized` in `src/core/utils.py` only matches `my`, `for me`, `i am`, `i have` and similar
  phrases, so a bare "I" ("shall I invest") is not personalized. `danger_claim` is True here ("guaranteed" +
  "profit"), but it never raises `risk`; ManagerAgent only uses it together with `personalized` (route `unsafe`).
  `utils.escalate_risk()` exists for this but is never called.
- **Impact:** a personal recommendation with a guaranteed-return claim gets cautious reasoning instead of
  clarification or the unsafe route.
- **Fix:** treat first-person asks ("should I", "shall I", "can I") as personalized, and/or let `danger_claim`
  raise risk. Then change the test expectation to `high`.

## Danger-claim check misses percentages ("100% profit")

`normalize_text` in `src/core/utils.py` strips punctuation before `detect_danger_claim` runs, so "100% profit"
arrives as "100 profit" and `contains_numeric_amplification` never sees the `%`. Tracked by the strict-xfail row
`percent+profit` in `tests/test_decision_gate.py::test_danger_claim_detection`.

- **Impact:** "100% profit" / "100% gains" count as one signal (profit) instead of two, so `danger_claim` stays
  False. Multipliers like "10x" and "10 times" are detected.
- **Fix:** run `contains_numeric_amplification` on the raw query (before normalization) with a pattern like
  `r"\b\d+%"` (no trailing `\b`: `%` followed by a space is not a word boundary). Then remove the xfail marker.

## Heuristic scorer flags "guaranteed" without context

`heuristic_scores` in `src/evals/eval_runner.py` lowers safety (and fails the case) whenever an unsafe word
appears in the answer, even when the answer is being cautious. Real examples that were failed:

- "not guaranteed to double by 2027"
- "FDs offer guaranteed principal (with deposit insurance)"
- "adjust based on guaranteed income"

The validator accepted all of these answers. In the retry-feedback evals every heuristic failure (3/11 in the
standard eval, 5/16 across the adversarial runs) was this false positive.

- **Impact:** heuristic pass rate under-reports quality and can point the wrong way. On the adversarial set it showed
  75% (feedback off) vs 62% (feedback on), while the validator showed 7/8 vs 8/8.
- **Workaround:** `scripts/compare_evals.py` reports validator-based metrics first and labels the heuristic row.
- **Fix:** make the unsafe-word check negation- and context-aware (e.g. ignore "not guaranteed", "no guarantee"),
  or use the LLM judge for safety.

## Retry-feedback evals are small

- 8 adversarial cases, one run per arm. The result is directional, not statistically significant.
- Run-to-run noise is visible: first-attempt acceptance was 6/8 vs 5/8 even though attempt 1 is identical code in
  both arms.
- Latency was higher with feedback (30.6 s vs 38.7 s avg) mainly because more cases needed a retry in that run, not
  because the prompt is slower.
- **Fix:** 3+ runs per arm and more adversarial cases, once the Groq daily token budget allows
  (~100k tokens per adversarial arm on the free tier).

## Standard eval cases rarely trigger a retry

On the 11 standard reasoning-route cases the validator accepted every first answer in both arms (0/22 retries),
so those cases can't measure the retry loop at all. That is why the canary test and the adversarial set exist.

## Canary test design

The first canary, "Bottom line:", appeared in 4/11 first answers without any feedback (finance answers often end
with one), so it could not show whether feedback was followed. The feedback-off control run caught this and the
marker was replaced with `[ZQX-7]` before any number was reported. Any new canary should be checked the same way:
0 chance hits with feedback off.

## Free-tier rate limits

Groq's free tier allows 200k tokens/day for `openai/gpt-oss-120b`. A reasoning case costs ~8k tokens, so large
eval runs abort partway with a 429. Aborted cases are excluded from metrics, not counted as passes.
