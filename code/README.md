# HackerRank Orchestrate · December 2026 — Campaign Budget Agent (`code/`)

Model-driven tool-calling marketing budget allocation agent, deterministic post-verifier, and whole-agent evaluator for **"Are the Campaigns Working?"**.

## 1. Architecture Overview

- **Model-Driven Orchestrator (`agent/orchestrator.py`, `prompts/system_prompt.md`):**
  Runs a genuine multi-turn tool-calling loop (`max_iterations=10`) over 12 registered tools using `google-genai` across a configurable `GEMINI_MODEL_POOL` (with shared per-model RPM pacing, automatic RPD pool rotation, and OpenRouter OpenAI-compatible failover). Captures per-case structured execution traces to `traces/<mode>/<case_id>.json`.
- **Read-Only Evidence & Multimodal Tools (`tools/db_tools.py`, `tools/media_tools.py`):**
  Enforces strict `<= as_of` SQL cutoffs across all 8 SQLite databases, dynamically loads all 30 markdown briefs in `dataset/campaign_briefs/`, separates active `ad_limits` (`effective_on <= as_of`, superseding resolved) from known future releases (`reported_on <= as_of < effective_on`), surfaces `ab_tests` arms verbatim, and inspects stills, multi-image carousels, and `.mp4` video segments on demand via `inspect_media` backed by an atomic disk cache (`.cache/media_cache.json`).
- **Deterministic Math & Post-Check Verifier (`tools/calc_tools.py`, `agent/verifier.py`, `agent/schemas.py`):**
  Provides exact arithmetic tools (`compute_allocation_plan`, `compute_test_feasibility`, `verify_budget_and_limits`), strict Pydantic v2 output schemas (`CampaignPlan`), and `verify_plan()` post-checks enforcing budget conservation, `eligible == 1`, scope/active-ad spend caps, indivisible block bookings, `<= as_of` citation cutoffs, secondary metric protection (`<=` / `>=`, `null` pending vs. `0` confirmed zero), SQLite metric-transcription accuracy, and rationale consistency—paired with a bounded repair loop (`max_repair_retries=2`) and non-destructive fail-safe overrides.
- **Whole-Agent Evaluator & Telemetry (`evaluation/evaluator.py`, `evaluation/main.py`, `agent/telemetry.py`):**
  Reviews 100% of requests across **Evidence**, **Reasoning**, and **Decision** pillars, emitting `evaluation/evaluation.md` and `evaluation/usage_report.md`.

## 2. Setup

Supports both **repository-root execution** (`<repo>/code/` alongside `<repo>/dataset/`) and **standalone extracted `code.zip` execution** (`<clean_dir>/` containing `main.py` alongside `<clean_dir>/dataset/` or pointing to `dataset/` via `--dataset-dir` / `DATASET_DIR`):

```bash
# From repository root:
python -m pip install -r code/requirements.txt
cp code/.env.example .env

# Or from standalone extracted code.zip directory:
python -m pip install -r requirements.txt
cp .env.example .env
```

Populate `GEMINI_API_KEY` (and optional `OPENROUTER_API_KEY` for failover) in `.env`. Never commit `.env`.

## 3. Reproducing `output.csv` and Evaluation Reports

Run the full 500-case scored batch (preserves exact input `case_id` row order of `dataset/marketing_requests.csv`, writes `output.csv` with UTF-8 + LF line endings, and emits `evaluation/evaluation.md` and `evaluation/usage_report.md`):

```bash
# Option A — From repository root:
python code/main.py --mode scored --concurrency 1 --resume

# Option B — From standalone extracted code.zip directory (auto-detects ./dataset or ../dataset, or pass --dataset-dir / DATASET_DIR):
python main.py --mode scored --concurrency 1 --resume --dataset-dir ./dataset --output ./output.csv
```

`config.py` resolves `dataset/` dynamically in order: `--dataset-dir` CLI flag -> `DATASET_DIR` env var -> `./dataset` (current working directory) -> `<code_dir>/dataset` -> `<code_dir>/../dataset`.

Useful CLI flags:
- `--mode [scored|sample]` — `scored` reads `dataset/marketing_requests.csv` -> `output.csv`; `sample` reads `dataset/sample_marketing_requests.csv` -> `evaluation/sample_predictions.csv` and diffs against `dataset/sample_output.csv`.
- `--dataset-dir PATH` — explicit path to `dataset/` (or set `DATASET_DIR` in environment).
- `--output PATH` — explicit output CSV path.
- `--resume` — skips already-completed valid checkpoints in `traces/<mode>/`.
- `--retry-failed` — re-runs only `FAIL`/`WARN` or fail-safe-overridden checkpoints while preserving `PASS` checkpoints.
- `--limit N` — optional row cap for smoke tests.

Re-run the standalone evaluator or unit test suite directly:

```bash
# Repository root:
python code/evaluation/main.py --mode scored
python -m pytest code/tests/ -v

# Standalone extracted code.zip directory:
python evaluation/main.py --mode scored --dataset-dir ./dataset --predictions ./output.csv
python -m pytest tests/ -v
```

## 4. How Comparison Results Are Used

- **Completed A/B comparisons (`status="analyzed"`):** `get_ab_tests` retrieves all arms and deliveries `<= as_of` along with verbatim `assignment_method`, `changed_element`, and `held_fixed`. The agent attributes lift to an isolated creative element only when all other elements were held fixed under clean randomized assignment; confounded multi-element changes compare full variants only. Multi-delivery arms are pooled only when post-flight roster reconciliation confirms disjoint eligible subjects (rejecting non-randomized prospecting refills, repeat-user or repeat-shopper batches, returning-account retries, and household-overlap contamination as causal proof).
- **Proposed follow-up tests (`status="proposed"`):** When pending/insufficient evidence blocks spend or suggests a creative edit (e.g., opening a video with a high-retention demo segment identified via `get_video_segments` and `inspect_media`), the agent specifies `arms`, `varied`, `held_fixed`, and `decision_rule`, and calls `compute_test_feasibility` to verify two-arm media + setup fees against post-rollout `available_for_test_usd`, recipient capacity, and day-zero result-date arithmetic (`start_date + ceil(required_per_arm / daily_per_arm) + review_days`). Rollout `unallocated_budget_usd` is computed from rollout `allocations_json` alone.

## 5. How the Evaluator Reviews Decisions

`evaluation/evaluator.py` audits every case independently against its saved trace, generated CSV row, and raw `<= as_of` SQLite ground truth:
1. **Evidence:** Verifies brief, scope, performance, and limit retrieval, strict `<= as_of` adherence (zero future citation leaks), and `inspect_media` invocation when active `ad_limits.reason` requires visual verification.
2. **Reasoning:** Verifies `decision_metrics_json` completeness and numerical match against SQLite calculations (`null` vs. `0`, `meets_limit`), internal consistency of test-feasibility fields, and citation coverage.
3. **Decision:** Verifies budget conservation (`±$0.01`), `eligible == 1`, scope and active ad caps, indivisible block compliance, secondary metric protection, and rationale alignment—assigning an explicit `PASS`, `WARN`, or `FAIL` verdict per `case_id` in `evaluation/evaluation.md`.

## 6. Model Costs, Quota Pacing & Reproducibility Notes

- **Costs:** Executed on free-tier Gemini pool models (`gemini-3.5-flash-lite`, `gemini-3.1-flash-lite`, `gemini-3.6-flash`) and `openrouter/free` failover (`$0.000000` actual API spend across all 500 scored requests; see `evaluation/usage_report.md` for full per-model call and token counts alongside paid reference rates).
- **Determinism & Nondeterminism:** All models run at `temperature=0.0`, and all SQLite cutoffs, metric calculations, greedy objective cap-filling (`compute_allocation_plan`), test-date arithmetic (`compute_test_feasibility`), and hard constraint gates (`verify_plan`) are 100% deterministic. Minor wording variations in LLM-authored `rationale`, `evidence_refs` phrasing, or free-tier router backend selection on `openrouter/free` can occur across fresh runs, while deterministic budget, cap, eligibility, and secondary-limit invariants are strictly invariant.
