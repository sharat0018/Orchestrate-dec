# 🏆 HackerRank Orchestrate · December 2026 — *"Are the Campaigns Working?"*

<p align="center">
  <img src="https://img.shields.io/badge/Global_Rank-%23130_of_4%2C448_(Top_3%25)-gold?style=for-the-badge" alt="Global Rank #130 of 4,448" />
  <img src="https://img.shields.io/badge/Final_Score-77.2_%2F_100-brightgreen?style=for-the-badge" alt="Final Score 77.2 / 100" />
  <img src="https://img.shields.io/badge/Scored_Cases-500_(0_FAILs)-blue?style=for-the-badge" alt="500 Scored Cases" />
  <img src="https://img.shields.io/badge/Unit_Tests-36_%2F_36_Passing-success?style=for-the-badge" alt="36/36 Passing" />
  <img src="https://img.shields.io/badge/API_Cost-%240.00_(Free--Tier_Pool)-informational?style=for-the-badge" alt="API Cost $0.00" />
</p>

> **A hybrid model-driven marketing budget allocation agent paired with deterministic SQLite grounding, multimodal creative inspection, and hard constraint verification.**

Built for the **HackerRank Orchestrate December 2026** challenge, this system acts as an automated marketing agency budget analyst across **30 client campaigns**, **8 SQLite databases**, **image/carousel/video creatives**, and **500 time-gated client requests**—deciding which ads to fund, how much to allocate, which creative edits to propose, and whether follow-up A/B tests are feasible.

---

## 📊 Official Competition Result

**Finished `#130` globally out of `4,448` participants (Top 3%)** with a final score of **`77.2 / 100`**:

| Evaluation Component | Score | Max |
| :--- | :---: | :---: |
| **Chat Transcript** (`log.txt` + `agent-trace.zip`) | **9.4** | 10 |
| **AI Technical Interview** | **20.4** | 30 |
| **Output CSV** (`500` scored requests) | **23.1** | 30 |
| **Code ZIP** (architecture, evaluator, tests, docs) | **24.3** | 30 |
| **Total Score** | **77.2** | **100** |

### Internal Run Telemetry (`500` Scored Requests)
- **Evaluator Verdicts ([`code/evaluation/evaluation.md`](code/evaluation/evaluation.md)):** `PASS = 467` · `WARN = 33` · `FAIL = 0` · `0 / 500` deterministic fail-safe overrides · `100%` exact input-row order preservation.
- **Sample Benchmark (`37` gold cases):** `34 / 37` exact dollar-for-dollar `allocations_json` matches against `dataset/sample_output.csv`.
- **Execution Telemetry ([`code/evaluation/usage_report.md`](code/evaluation/usage_report.md)):** `2,131` total LLM calls (`19,237,309` tokens) across free-tier Gemini pool models (`gemini-3.5-flash-lite`, `gemini-3.1-flash-lite`, `gemini-3.6-flash`) + `openrouter/free` failover at **`$0.000000`** total API spend.

---

## 🧠 Core Approach: Splitting AI Judgment from Deterministic Math

The central design principle of this solution is **never letting an LLM do arithmetic or enforce hard boundaries mentally, and never hardcoding brittle rules for unstructured human judgment**.

Instead, responsibilities are strictly divided:

| Layer | Owned By | What It Does |
| :--- | :--- | :--- |
| **Investigation & Unstructured Judgment** | **LLM Agent** (`Orchestrator` + `inspect_media`) | Chooses which tools to call; inspects images, carousels, and `.mp4` video segments; checks creative copy/language alignment; judges A/B test causal validity (filtering confounded or non-randomized refills); and extracts plain-English constraints from `ad_limits.reason` and request text. |
| **Data Cutoffs, Math & Enforcement** | **Deterministic Python** (`db_tools`, `calc_tools`, `verifier`) | Enforces strict `<= as_of` temporal cutoffs across all 8 SQLite DBs; ranks candidates by objective and greedily fills caps (`compute_allocation_plan`); computes A/B test budgets & day-zero result dates (`compute_test_feasibility`); validates strict Pydantic v2 schemas (`CampaignPlan`); and enforces hard invariants (`verify_plan`). |

### End-to-End Architecture

```mermaid
flowchart LR
    REQ["Marketing Request<br/>(case_id, as_of, budget, objective)"] --> ORCH["Model-Driven Orchestrator<br/>(max_iterations = 10)"]

    subgraph TOOLS["12 Registered Tools"]
        DB["Read-Only SQLite & Briefs<br/>(strict <= as_of cutoffs)"]
        MEDIA["inspect_media<br/>(Stills, Carousels, MP4 + Cache)"]
        CALC["Deterministic Calculators<br/>(compute_allocation_plan,<br/>compute_test_feasibility)"]
    end

    ORCH <-->|Tool Calls & Exclusions| TOOLS
    ORCH -->|Candidate CampaignPlan JSON| VER["Deterministic Verifier<br/>(verify_plan)"]
    VER -->|Violation Feedback| REP["Bounded Repair Loop<br/>(max_repair_retries = 2)"]
    REP --> VER
    VER -->|Pass| CSV["Ordered output.csv<br/>(UTF-8, LF, 1:1 case_id order)"]
    VER -->|Exhausted Retries| FS["Non-Destructive Fail-Safe<br/>(Clamp / Strip Violating Spend)"]
    FS --> CSV
    CSV --> EVAL["3-Pillar Evaluator<br/>(Evidence · Reasoning · Decision)"]
```

---

## ⚙️ Deep Dive Into Each Subsystem

### 1. Model-Driven Orchestrator & Free-Tier Quota Resilience ([`code/agent/orchestrator.py`](code/agent/orchestrator.py))
- **Genuine Multi-Turn Tool Loop:** Runs up to `MAX_ITERATIONS=10` turns over `12` registered tools (`TOOL_SCHEMAS`), loading instructions dynamically at runtime from [`code/prompts/system_prompt.md`](code/prompts/system_prompt.md).
- **Shared Per-Model RPM Pacer & RPD Rotation ([`code/config.py`](code/config.py)):** `PerModelRpmPacer` (`SHARED_RPM_PACER`) coordinates request spacing (`60.0 / GEMINI_RPM_LIMIT`, default `14` RPM) across both the orchestrator and `inspect_media` so concurrent calls don't burst past free-tier limits.
- **Smart Error Classification (`classify_api_error`):** Separates **RPM/transient** errors (exponential backoff retry on the same model) from **RPD (daily quota) exhaustion** (marks the model exhausted for the run and rotates immediately to the next model in `GEMINI_MODEL_POOL`, failing over to `OpenRouterAdapter` on `openrouter/free` only after the Gemini pool is spent).
- **Structured Finalization:** Finalization and repair turns pass `response_schema=CampaignPlan` with `response_mime_type="application/json"`, falling back cleanly to plain JSON + Pydantic validation if a provider rejects complex schema constraints.

### 2. Temporal-Safe Data & Multimodal Inspection ([`code/tools/db_tools.py`](code/tools/db_tools.py), [`code/tools/media_tools.py`](code/tools/media_tools.py))
- **Zero Hardcoding & Read-Only SQLite:** Connects to all 8 SQLite databases in read-only mode (`?mode=ro`) and dynamically indexes all 30 campaign briefs in `dataset/campaign_briefs/` at runtime. Zero `case_id`, `campaign_id`, or `ad_id` overrides exist anywhere in production code.
- **Strict `as_of` Temporal Separation:**
  - Excludes all records with `reported_on > as_of` or `delivery_date > as_of`.
  - Separates **active limits** (`reported_on <= as_of` and `effective_on <= as_of`, resolving superseding history) from **known future limits** (`reported_on <= as_of < effective_on`).
  - Preserves JSON `null` for pending/unsettled metrics (`meets_limit: null`) vs. numeric `0` for confirmed zero rates.
- **High-Signal Compound Bundle (`get_case_evidence_bundle`):** Composes brief, scopes (`eligible=1`, `eligible=0`, and `case_id IS NULL` peer scopes), performance, limits, A/B tests, and creatives in one call, attaching a pre-sorted `eligible_candidates_summary` table while keeping all granular tools registered so the model still drives its own investigation.
- **On-Demand Multimodal Inspection (`inspect_media`):** Inspects `.jpg` stills, multi-image carousels, and timestamped `.mp4` video segments (matching `video_segment_metrics`) using Gemini vision with RPD pool failover and a thread-safe atomic disk cache (`.cache/media_cache.json`) that never caches transient `unverified` failures.

### 3. Deterministic Allocation, Test Math & Verification Gate ([`code/tools/calc_tools.py`](code/tools/calc_tools.py), [`code/agent/verifier.py`](code/agent/verifier.py))
- **Objective-Priority Cap Filling (`compute_allocation_plan`):** Once the LLM finishes investigating and passes any `excluded_pairs`, `custom_caps`, `shared_max_spend_usd`/`shared_caps`, `indivisible_block_usd`, `single_block_mode`, `outcome_value_by_ad`, `projected_reservation_usd`/`reservation_mode`, or `partial_window_overrides`, Python deterministically ranks passing candidates by `cost_per_outcome`, `net_value`, or `max_confirmed_outcomes` and greedily fills effective caps (`min(scope_cap, active_ad_cap, shared_cap)`).
- **Test Feasibility (`compute_test_feasibility`):** Deterministically calculates two-arm media + one-time fees (`2 * per_arm_cost_usd + one_time_fee_usd`) against post-rollout `unallocated_budget_usd`, recipient capacity, and day-zero result-date arithmetic (`start_date + ceil(required_per_arm / daily_per_arm) + review_days`).
- **Hard Post-Checks & Bounded Repair (`verify_plan`):** Validates strict Pydantic v2 [`CampaignPlan`](code/agent/schemas.py) schemas, budget conservation (`±$0.01`), `eligible == 1`, individual/shared caps, single/indivisible blocks, campaign `ad_variant_id` membership, `<= as_of` citation cutoffs, `decision_metrics` completeness and `1%` SQLite metric accuracy (`meets_limit` exact match), comparison consistency, and rationale alignment.
  - Violations feed back into up to `MAX_REPAIR_RETRIES=2` targeted LLM repair calls (across all 500 scored cases, **`258 / 258` cases entering repair recovered cleanly**: `190` on attempt 1, `68` on attempt 2, `0 / 500` fail-safe overrides needed).

### 4. Whole-Agent Evaluator & Order-Preserving Runner ([`code/evaluation/evaluator.py`](code/evaluation/evaluator.py), [`code/main.py`](code/main.py))
- **3-Pillar Independent Audit:** Evaluates 100% of cases across **Evidence** (tool retrieval, `<= as_of` citations, `inspect_media` execution when signaled), **Reasoning** (SQLite metric parity, comparison field consistency, citations), and **Decision** (budget, eligibility, caps, secondary limits, rationale consistency).
- **Resumable Async Batch Runner:** Executes asynchronously with `asyncio.Semaphore`, atomic per-case trace checkpoints (`code/traces/<mode>/<case_id>.json`), `--resume` / `--retry-failed` support, and strict 1:1 input `case_id` row ordering with UTF-8 + LF line endings.

---

## 📁 Repository Structure

```text
├── code/
│   ├── main.py                     # Order-preserving async batch runner (--mode, --resume, --retry-failed)
│   ├── config.py                   # Dynamic dataset discovery, model pool, shared RPM pacer, token pricing
│   ├── requirements.txt            # Minimal runtime & test dependencies
│   ├── .env.example                # Environment template (API keys & model pool config)
│   ├── prompts/
│   │   └── system_prompt.md        # Runtime analyst instructions loaded dynamically by orchestrator
│   ├── agent/
│   │   ├── orchestrator.py         # Tool-calling loop, Gemini/OpenRouter adapters, repair loop
│   │   ├── schemas.py              # Strict Pydantic v2 output contracts & compact CSV serializer
│   │   ├── verifier.py             # Deterministic post-checks & non-destructive fail-safe overrides
│   │   └── telemetry.py            # Thread-safe token, latency, rotation & cost tracker
│   ├── tools/
│   │   ├── db_tools.py             # Read-only <= as_of SQLite & markdown brief tools
│   │   ├── calc_tools.py           # Deterministic allocation, feasibility & limit math
│   │   └── media_tools.py          # Multimodal image/carousel/video inspector + atomic cache
│   ├── evaluation/
│   │   ├── evaluator.py            # 3-pillar whole-agent evaluator + sample diffing
│   │   ├── main.py                 # Standalone evaluator CLI
│   │   ├── evaluation.md           # Full 500-case per-case verdict report
│   │   └── usage_report.md         # Full-run token, model & cost breakdown
│   └── tests/
│       ├── test_tools.py           # 19 unit tests for config, schemas, SQLite, math & media cache
│       └── test_agent_pipeline.py  # 17 unit tests for orchestrator, failover, verifier & batch runner
├── dataset/                        # Challenge SQLite DBs, campaign briefs, media & request CSVs
├── output.csv                      # Generated 500-row scored submission
├── problem_statement.md            # Official HackerRank Orchestrate December 2026 specification
├── SUBMISSION.md                   # Packaging & submission guide
└── README.md                       # You are here
```

---

## 🚀 Setup & Reproduction

Supports both **repository-root execution** and **standalone extracted `code.zip` execution** (`config.py` auto-discovers `dataset/` via `--dataset-dir`, `DATASET_DIR`, `./dataset`, `code/dataset`, or `../dataset`).

```bash
# 1. Install dependencies
python -m pip install -r code/requirements.txt

# 2. Configure API keys (never commit .env)
cp code/.env.example .env
# Add GEMINI_API_KEY (and optional OPENROUTER_API_KEY for failover)
```

### Run Commands

```bash
# Run the full 500-case scored batch (writes ./output.csv + evaluation reports)
python code/main.py --mode scored --concurrency 1 --resume

# Re-run only WARN/FAIL checkpoints if resuming after a partial batch
python code/main.py --mode scored --concurrency 1 --resume --retry-failed

# Run on the 37 sample requests and diff against dataset/sample_output.csv
python code/main.py --mode sample --concurrency 1

# Re-run the standalone evaluator on existing output.csv & traces
python code/evaluation/main.py --mode scored

# Run the full 36-test unit suite
python -m pytest code/tests/ -v
```

---

## 🔍 Honest Engineering Takeaways & Trade-Offs

- **What worked exceptionally well:**
  - Separating **LLM investigation** from **`compute_allocation_plan` deterministic math** eliminated mental cap-subtraction and objective-sorting errors, jumping our sample allocation accuracy from `20/37` to **`34/37`** before the final scored run.
  - Feeding exact field-level violation paths into the **bounded 2-retry repair loop** achieved **`258/258` clean recoveries** (`190` on retry 1, `68` on retry 2) with **`0/500` fail-safe overrides**.
- **Known limitations & what I'd harden next:**
  - **Language/script enforcement:** `_detect_script_hint` currently passes script tags (`Devanagari`, `Telugu`, `Korean`, `CJK`, `Spanish`) as an informational hint to the LLM; adding a deterministic cross-script check inside `verify_plan` would guarantee missed script mismatches are caught post-hoc.
  - **Evaluator independence & soft `WARN` cleanup:** `evaluate_single_case` shares `verify_plan` with the generator (checking rule/SQLite compliance rather than unseen optimality), and `33/500` earlier checkpoints still carry soft `WARN`s (`20` `comparison_available_budget_mismatch`, `1` `proposed_comparison_empty_finding`, plus pre-pool-rotation media warnings) that a `--retry-failed` pass would clean up.
  - **Router nondeterminism:** Free-tier `openrouter/free` calls (`1,183 / 2,131`) depend on OpenRouter's backend model routing; all deterministic math, cutoffs, and `verify_plan` invariants remain 100% reproducible at `temperature=0.0`.

---

## 📚 Challenge Reference
- Official problem specification: [`problem_statement.md`](./problem_statement.md)
- Detailed code-level documentation: [`code/README.md`](./code/README.md)
- Submission & trace export spec: [`SUBMISSION.md`](./SUBMISSION.md)
