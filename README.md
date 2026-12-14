# judgy

Config-driven **LLM-as-a-judge** pipeline for selection processes.

It reads a CSV, checks deterministic eligibility rules, asks a model to score each
candidate against weighted rubrics, and turns the scores into a ranked selection
using a decision strategy you configure. Everything application-specific lives in
one TOML file; no Python changes are needed to evaluate a new process.

## How it works

```
load CSV ──Send per candidate──▶ eligibility
                                    │
                     ineligible ────┼──────────────▶ aggregate
                                    │
                     eligible ──▶ criterion 1 ─┐
                                  criterion 2 ──┼──▶ aggregate ──▶ decide ──▶ reports
                                  criterion N ──┘
```

- **Eligibility** runs first and is deterministic (no model). It can block a
  candidate or apply a fixed penalty.
- **Criteria** are evaluated in parallel per candidate. Each criterion has its own
  Markdown rubric, weight and description.
- **Aggregation** is a weighted mean minus penalties, clamped to 0-10.
- **Decision** ranks eligible candidates with configurable tie-breaks and selects
  using `top_k`, `threshold`, `quota` or a Python hook.
- **Reports** are CSV, Markdown and JSON; every candidate's full evaluation is
  written as JSON.

The graph is built with [LangGraph](https://langchain-ai.github.io/langgraph/):
one task per candidate, one task per criterion, with a single concurrency cap.
Business logic lives in pure functions; graph nodes only adapt state.

## Quickstart

```bash
uv sync
cp config.example.toml config.toml
cp .env.example .env          # then fill in the API key
uv run judgy --config config.toml
```

The bundled example uses synthetic candidates in `examples/` and the `gemini`
provider. Change `[llm]` to use OpenAI or any OpenAI-compatible endpoint.

```bash
uv run judgy --config config.toml --no-cache   # ignore previous scores
uv run judgy --config config.toml --concurrency 8
```

`--concurrency` caps evaluations in flight. Since each criterion is one model
call, this is also the practical cap on parallel API calls.

## Configuration

See `config.example.toml` for a full working file. Paths are relative to the
config file.

### `[dataset]`

| Key | Meaning |
|---|---|
| `path` | CSV file, UTF-8 (a BOM is fine) |
| `columns` | internal key → CSV header |
| `id_fields` | fields that identify a candidate; also used as the report label |
| `dedupe_by` | fields whose values must be unique; the most recent row wins |
| `submitted_at` | optional column used to order rows and pick duplicate survivors |
| `group` | optional column used for grouping in reports |
| `profile_fields` | ordered list of `{ key, label }` tables sent to the model |

Only `profile_fields` reach the LLM. Names, emails, IDs or any other column not
listed there are never sent, which keeps the judge focused on evidence and makes
blinding easy. Values are HTML-escaped before entering the prompt, so a candidate
cannot close the `<profile>` block and inject instructions.

An empty CSV, a CSV with no usable rows, or a missing mapped column stops the run
before anything is written.

### `[[criteria]]`

| Key | Meaning |
|---|---|
| `id` | lowercase identifier (`[a-z0-9_]`), also used as a score key |
| `description` | short label shown in the prompt and reports |
| `weight` | must sum to 1.0 across criteria |
| `rubric` | path to a Markdown rubric |

### `[[eligibility]]`

Deterministic rules over any mapped column, applied in order.

| Key | Meaning |
|---|---|
| `field` | mapped column key |
| `op` | `lt`, `lte`, `gt`, `gte`, `eq`, `contains`, `in` |
| `value` | number for comparisons, string for `eq`/`contains`, list for `in` |
| `action` | `block` (ineligible) or `penalty` (subtract points) |
| `points` | required for `penalty` |
| `reason` | shown in reports |

Numeric comparisons ignore candidates with a missing or non-numeric value.
`eq`, `contains` and `in` are case- and accent-insensitive.

### `[llm]`

| Key | Meaning |
|---|---|
| `provider` | `gemini`, `openai` or `openai_compatible` |
| `model` | provider model name |
| `temperature` | default `0.1` |
| `max_concurrency` | max evaluations in flight |
| `max_retries` | provider-level retries |
| `validate` | ping the provider before the run (default `true`) |
| `base_url` | required for `openai_compatible` |
| `api_key_env` | env var with the key (default `GOOGLE_API_KEY` / `OPENAI_API_KEY`) |

Keys are read from the environment or a `.env` next to the config. For local
OpenAI-compatible servers, a missing key is replaced with a placeholder.

### `[prompt]`

| Key | Meaning |
|---|---|
| `role` | system role sentence |
| `language` | language of rationales and reports |
| `fairness` | list of fairness rules added to every criterion prompt |

The default fairness rules tell the model to judge written evidence only, ignore
institutional prestige and demographics, prefer specificity over volume, and pick
the lower band when evidence is ambiguous.

### `[decision]`

| Key | Meaning |
|---|---|
| `strategy` | `top_k`, `threshold`, `quota` or `custom` |
| `tiebreak` | ordered keys; prefix `-` for descending. Must include `final_score` |
| `k` | `top_k`: number selected; optional global cap for `quota` |
| `min_score` | `threshold`: minimum final score |
| `group_by`, `max_per_group` | `quota`: at most N per group |
| `custom.entrypoint`, `custom.options` | `custom`: Python hook |

Tie-break keys can be `final_score`, a criterion id, or any mapped column. A
candidate is only eligible for selection when it passed the rules and every
criterion produced a valid score; failed evaluations are listed as errors, never
silently scored as zero.

#### Custom decision hook

```python
# my_hook.py
def choose(results, options):
    # `results` is already ranked and contains only eligible, scored candidates.
    budget = options.get("budget", 10)
    return [result["id"] for result in results if result["criteria_scores"]["c1"] >= 6][:budget]
```

```toml
[decision]
strategy = "custom"
tiebreak = ["-final_score"]

[decision.custom]
entrypoint = "my_hook:choose"

[decision.custom.options]
budget = 10
```

The hook receives copies of the ranked results and returns candidate ids in the
order they should be selected. Unknown or ineligible ids raise an error. The hook
can reorder and filter, but cannot select outside the eligible set.

### `[output]`

| Key | Meaning |
|---|---|
| `dir` | report directory (default `results`) |
| `labels` | optional overrides for the four decision labels |

Reports: `ranking.csv`, `selected.csv`, `ranking.md`, `summary.json`, and
`candidates/<id>.json` per candidate. `summary.json` includes decision counts,
cutoff score, criteria and per-group coverage.

### `[cache]`

| Key | Meaning |
|---|---|
| `enabled` | default `true` |
| `dir` | default `<output.dir>/cache` |

The cache is content-addressed. The key covers the model, temperature, prompt,
rubrics, weights, eligibility rules, profile fields and the full candidate row, so
changing any input re-evaluates automatically. Files are written atomically; a
corrupt or unreadable entry is ignored and replaced. Failed evaluations are not
cached, so the next run retries them.

## Project layout

```
config.example.toml
examples/            synthetic candidates and rubrics
src/judgy/
  cli.py             command line
  config.py          TOML loading and validation
  dataset.py         CSV mapping, dedupe, profile rendering
  rules.py           deterministic eligibility
  llm.py             provider adapter and JSON parsing
  pipeline.py        LangGraph wiring and cache use
  scoring.py         weighted score
  decision.py        ranking and strategies
  reports.py         CSV, Markdown, JSON output
  cache.py           atomic content-addressed cache
tests/               41 tests, no network or API key required
```

## Development

```bash
uv run pytest
```

The pipeline test uses a fake judge, so the whole flow runs offline.

## Privacy

Use synthetic or consented data. Keep real candidate data, `.env` files and
generated reports out of version control; the provided `.gitignore` covers
`data/`, `results/`, `.env` and `config.toml`. The bundled example is entirely
fictional.

## Credits

The first version of this pipeline was the internal **Judge-Converge** project,
built to evaluate applicants for the Converge Challenge. This repository is a
generic rewrite of that design. The original is kept locally under `old-judge/`
and is not part of the distributed tree. Check the original project's terms before
publishing this fork if you reuse its prompts or rubrics verbatim.
