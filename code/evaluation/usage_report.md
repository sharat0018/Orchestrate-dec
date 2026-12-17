# Token Usage and Cost Report

- **Run mode:** `scored`
- **Generated (UTC):** `2026-12-13T11:22:20Z`
- **Requests processed:** `500`
- **Total model calls:** `2131`
- **Total input tokens:** `16,997,808`
- **Total output tokens:** `2,239,501`
- **Total tokens:** `19,237,309`
- **Average tokens per request:** `38,474.62`
- **Estimated total cost (USD):** `$0.000000`
- **Estimated cost per request (USD):** `$0.000000`
- **Model rotations (`model_rotation_count`):** `1`

## Per-Model & Per-Provider Breakdown

| Provider | Model | Calls | Input Tokens | Output Tokens | Total Tokens | Avg Latency (ms) | Est. Cost (USD) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `google-genai` | `gemini-3.1-flash-lite` | 618 | 4,961,034 | 243,370 | 5,204,404 | 4369.5 | $0.000000 |
| `google-genai` | `gemini-3.5-flash-lite` | 318 | 2,734,771 | 153,501 | 2,888,272 | 4249.5 | $0.000000 |
| `google-genai` | `gemini-3.6-flash` | 12 | 114,010 | 6,118 | 120,128 | 8820.4 | $0.000000 |
| `openrouter` | `openrouter/free` | 1183 | 9,187,993 | 1,836,512 | 11,024,505 | 6656.4 | $0.000000 |

## Calls by Purpose

- `agent_loop`: 1742
- `media_inspect`: 63
- `repair`: 326

## Pricing Assumptions (USD per 1M Tokens)

| Model | Provider | Input ($/1M) | Output ($/1M) |
| --- | --- | ---: | ---: |
| `gemini-3.1-flash-lite` | `google-genai` | $0.00 | $0.00 |
| `gemini-3.5-flash-lite` | `google-genai` | $0.00 | $0.00 |
| `gemini-3.6-flash` | `google-genai` | $0.00 | $0.00 |
| `gemini-3.8-flash` | `google-genai` | $0.15 | $0.60 |
| `gemini-4-hydrogen` | `google-genai` | $1.25 | $5.00 |
| `google/gemini-4-neon` | `openrouter` | $2.50 | $10.00 |
| `openrouter/free` | `openrouter` | $0.00 | $0.00 |
