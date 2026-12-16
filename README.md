<p align="center"><img src="assets/bee.svg" width="96" alt="bee-judgy logo"></p>

<h1 align="center">🐝 bee-judgy</h1>

<p align="center"><strong>Config-driven LLM-as-a-judge pipeline for selection processes.</strong></p>

<p align="center">
  <a href="https://github.com/vitornegromonte/bee-judgy/actions/workflows/ci.yml"><img src="https://github.com/vitornegromonte/bee-judgy/actions/workflows/ci.yml/badge.svg" alt="CI status"></a>
</p>

It reads candidates from a CSV, checks deterministic eligibility rules, optionally
extracts ontologies from candidate files, asks an LLM to score each candidate
against weighted Markdown rubrics, and turns the scores into an auditable ranked
selection. Everything application-specific lives in one TOML file — no Python
changes are needed to evaluate a new process.

bee-judgy is designed for transparent, reproducible, blinded review:

- **Model-visible data is explicit.** Only the profile fields you list (and
  extracted artifact summaries) reach the LLM; escaped input is marked as
  untrusted candidate data.
- **Deterministic gate before any model call.** Eligibility rules can block or
  penalize candidates, and malformed model answers are retried once before
  becoming errors instead of hidden zeros.
- **Decisions are configurable.** Use `top_k`, `threshold`, per-group `quota`, or
  a Python hook, with multi-key tie-breaks.
- **Runs are cheap to repeat and easy to audit.** Evaluations and artifacts are
  content-addressed and cached; reports come with rubric hashes, a config hash,
  model/provider metadata and optional redaction of non-profile columns.
- **Candidate artifacts become structured evidence.** Local files or public URLs
  are stored once by content hash in SQLite + blob storage and summarized as
  property-graph ontologies for every criterion or a dedicated rubric.

The project is **bee-judgy**; the Python package and source directory stay `judgy`.

## How it works

```
load CSV ──▶ artifacts (optional) ──Send per candidate──▶ eligibility
                                                            │
                                             ineligible ────┼──────────────▶ aggregate
                                                            │
                                             eligible ──▶ criterion 1 ─┐
                                                          criterion 2 ──┼──▶ aggregate ──▶ decide ──▶ reports
                                                          criterion N ──┘
```

- **Artifacts** (optional) download or copy candidate files and extract one
  ontology per file with the external `ontology-anything` CLI. The compact,
  escaped summary is stored and appended to every criterion prompt.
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
uv run bee-judgy --config config.toml
```

The bundled example uses synthetic candidates in `examples/` and the `gemini`
provider. Change `[llm]` to use OpenAI or any OpenAI-compatible endpoint.

```bash
uv run bee-judgy --config config.toml --no-cache   # ignore previous scores
uv run bee-judgy --config config.toml --concurrency 8
uv run bee-judgy --config config.toml --prune-artifacts  # clean orphaned blobs
```

`--concurrency` caps evaluations in flight. Since each criterion is one model
call, this is also the practical cap on parallel API calls. Requires Python 3.11+.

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

Only `profile_fields` (plus extracted artifact summaries when `[artifacts]` is
enabled) reach the LLM. Names, emails, IDs or any other column not listed there
are never sent, which keeps the judge focused on evidence and makes blinding easy.
Values are HTML-escaped before entering the prompt, so a candidate cannot close
the `<profile>` block and inject instructions.

An empty CSV, a CSV with no usable rows, or a missing mapped column stops the run
before anything is written.

### `[artifacts]`

Optional pipeline that turns candidate files into ontologies using the Apache-2.0
[ontology-anything](https://github.com/gogoymh/ontology-anything) CLI. Install it
separately (`cargo install --git https://github.com/gogoymh/ontology-anything` or
a release binary) and point `command` at it. It is not a Python dependency, so
the rest of bee-judgy runs without it.

| Key | Meaning |
|---|---|
| `enabled` | default `false` |
| `field` | mapped column containing artifact URLs/paths, separated by `;` or newlines |
| `dir` | local artifact root, and where downloads/ontologies are stored (default `artifacts`) |
| `command` | extractor executable (default `ontology-anything`) |
| `offline` | default `true`: pass `--offline` (zero model calls for tables, code, JSON, etc.) |
| `timeout` | per-download and per-extraction timeout in seconds (default `120`) |
| `max_bytes` | max size per artifact (default `20000000`) |
| `max_files` | max artifacts processed per candidate (default `2`) |

Artifact values can be:

- **Local files** resolved inside `artifacts.dir`; paths escaping that directory
  are rejected.
- **Public `http(s)` URLs**, downloaded into `artifacts.dir`. Private, loopback
  and link-local addresses are rejected before and during redirects; size and
  time are bounded.

Storage is content-addressed and deduplicated:

- `artifacts.dir/blobs/<prefix>/<sha256><ext>` stores each unique file once.
- `artifacts.dir/artifacts.sqlite3` indexes it in three tables: `blobs` (path,
  size, suffix), `ontologies` (property-graph JSON, entity/relation counts, keyed
  by content hash and extractor view) and `artifacts` (candidate, source, hash
  and any error).

Writes are atomic. Identical files and ontologies are reused across candidates and
runs; local files are hashed each run and copied only when their content is new;
URL downloads are reused through the index when caching is enabled, and
`--no-cache` re-downloads/re-extracts. Parallel candidates sharing a file extract
its ontology once. Stale temp files from crashed downloads or extractions are
removed on startup. Records include source, stored blob path, an `ontology`
reference `{sha256, view}` into SQLite, content hash, entity/relation counts and
any error.

`--prune-artifacts` removes blobs and ontologies that no artifact row references,
plus stray untracked files under `artifacts.dir/blobs`.

```bash
sqlite3 artifacts/artifacts.sqlite3 "select sha256, entities, relations from ontologies"
```

All three uses work together:

1. **Stored** automatically, counted in `summary.json`, listed as
   `artifact_sources`/`artifact_errors` in the ranking CSV, and included in each
   `candidates/<id>.json`.
2. **Extra evidence** for every criterion: a bounded, HTML-escaped summary (up to
   15 entities and 20 relations per artifact) is appended under `<artifacts>` in
   the prompt.
3. **Dedicated criterion**: add another `[[criteria]]` entry and rebalance weights
   to 1.0. `examples/rubrics/artifacts.md` is a starting rubric; see the commented
   block in `config.example.toml`.

Per-artifact download or extraction failures are recorded and the run continues.
A missing extractor when artifacts are enabled stops the run before any LLM call.

`offline = true` does not extract prose from PDFs or images; set
`offline = false` (ontology-anything then uses its own `OPENROUTER_API_KEY`) if
you need that.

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
order they should be selected. `my_hook` can be an installed module or a module
next to the config file (`entrypoint = "my_hook:choose"`). Unknown or ineligible
ids raise an error. The hook can reorder and filter, but cannot select outside the
eligible set.

### `[output]`

| Key | Meaning |
|---|---|
| `dir` | report directory (default `results`) |
| `labels` | optional overrides for the four decision labels |
| `redact_non_profile` | default `false`: keep non-profile columns out of persisted reports, candidate JSON and cache entries |

Reports: `ranking.csv`, `selected.csv`, `ranking.md`, `summary.json`, and
`candidates/<id>.json` per candidate. CSV cells are guarded against spreadsheet
formula injection and Markdown/HTML in candidate-controlled labels is escaped.

`summary.json` includes decision counts, cutoff score, criteria (with rubric
SHA-256 hashes) and per-group coverage, plus reproducibility metadata: package
version, prompt template version, `config_hash`, model, provider, temperature and
base URL. With `redact_non_profile = true`, only `id_fields` and `profile_fields`
are persisted, while profile fields stay visible and report labels remain.

### `[cache]`

| Key | Meaning |
|---|---|
| `enabled` | default `true` |
| `dir` | default `<output.dir>/cache` |

The cache is content-addressed. The key covers the model, temperature, base URL,
prompt template, rubrics, weights, eligibility rules and only the candidate fields
that can affect scoring (profile fields, eligibility fields and artifact
summaries); changing an unused column does not trigger re-evaluation. Files are
written atomically; a corrupt or unreadable entry is ignored and replaced. Failed
evaluations are not cached, so the next run retries them.

## Project layout

```
assets/bee.svg       logo
config.example.toml
examples/            synthetic candidates and rubrics
src/judgy/
  cli.py             command line
  brand.py           shared name, bee mark and tagline
  config.py          TOML loading and validation
  dataset.py         CSV mapping, dedupe, profile rendering
  artifacts.py       download/copy artifacts and extract ontologies
  artifact_store.py  SQLite index and content-addressed blob storage
  rules.py           deterministic eligibility
  llm.py             provider adapter and JSON parsing
  pipeline.py        LangGraph wiring and cache use
  scoring.py         weighted score
  decision.py        ranking and strategies
  reports.py         CSV, Markdown, JSON output
  cache.py           atomic content-addressed cache
tests/               103 tests (unit + Hypothesis property tests), offline
```

## Development

```bash
uv sync
uv run pytest -q
uv build
```

Property-based tests use Hypothesis and run as part of `pytest`. Mutation
testing is configured in `pyproject.toml` for the core modules (`text`, `rules`,
`scoring`, `llm`, `decision`) and runs offline in under a minute:

```bash
uv run mutmut run --max-children 4
uv run mutmut export-cicd-stats
```

Current mutation score: 421/424 killed. The three survivors are equivalent
mutants of the pre-normalized rule cache in `src/judgy/rules.py` that only
recompute the same normalized value.

CI runs the test suite and builds the package on every push and pull request
(`.github/workflows/ci.yml`). The pipeline tests use a fake judge and fake
artifact extractor, so the whole flow runs offline. A real end-to-end run requires
a provider API key (and `ontology-anything` only if `[artifacts]` is enabled).

## Privacy

Use synthetic or consented data. Keep real candidate data, `.env` files,
downloaded artifacts and generated reports out of version control; the provided
`.gitignore` covers `data/`, `results/`, `artifacts/`, `.env` and `config.toml`.
The bundled example is entirely fictional.
