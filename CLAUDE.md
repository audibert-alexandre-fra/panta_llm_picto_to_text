# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Translates French text into pictogram sequences for AAC (Augmentative and Alternative Communication), using an LLM (via vLLM/transformers/llama-cpp) plus a sentence-embedding matcher over a pictogram lexicon (e.g. ARASAAC).

## Setup

- Python 3.11, managed via `uv` (`pyproject.toml` + `uv.lock`)
- Activate venv: `source .venv/bin/activate`
- Key deps: `vllm`, `datasets`, `sentence-transformers`, `jsonschema`, `fire`, `instanttensor`
- No test suite exists in this repo.

## Running the pipelines

All entrypoints live in `src/llmtext2picto/` and **must be run from that directory** — they use bare (non-package) relative imports (`llm_backend`, `matcher`), not `llmtext2picto.llm_backend`.

- `llm_text2picto.py` — original two-mode pipeline, `Fire(main)` CLI
- `llm_text2picto_guided.py` — variant that injects pre-assigned pictogram IDs from a JSON `picto` field into the RAG candidate pool via `matcher.lookup()` (does not force selection)
- `llm_text2picto_review.py` — three-step pipeline: generate concepts → RAG match → have the LLM **review/correct** an existing proposed sequence (from a `picto` field) rather than select from scratch; has structured logging via `setup_logger()` (`--log_file`, `--log_level`) instead of bare prints

Example:
```
python llm_text2picto.py output.parquet --model openai/gpt-oss-120b --dataset_path input.json --do_rag
```

Common options across the three scripts (see each `main()` signature for the authoritative list):
- Input: `dataset_path` (`.parquet`, `.json`, or a HF dataset id), `dataset_split`, `text_column`, `result_column`
- Modes: `--do_rag` (retrieve k-best candidates, then select in a second LLM call) vs. default (generate (lemma, definition) → 1-best match); `--do_eval` (LLM rates output on 8 rubric criteria, `llm_text2picto.py` only)
- Sharding/resume: `--num_shards`/`--shard` (interleaved for JSON via `[shard::num_shards]`, contiguous `.shard()` for HF datasets), `--resume` + `--save_every N` (skips instance IDs already present in the output parquet)
- Backend: `--backend vllm` (default/fastest), `transformers` (fallback), `llama-cpp` (**not currently functional**)
- `--reasoning_parser gpt-oss` (default), `chatml`, `gemma4` — must match the backend model's actual chat/reasoning format
- `--offline`: sets `HF_HUB_OFFLINE=1`, loads the model from a local `models/` dir instead of the Hub
- Default `source_language` is `'French'`, hardcoded per-script at module level

Instance IDs are synthesized as `f'{dataset_path}:{dataset_split}:{global_index}'` and are what `--resume` matches against — don't change dataset_path/split between resumed runs.

## Architecture

**Pipeline shape** (`llm_text2picto.py` / `llm_text2picto_guided.py` / `llm_text2picto_review.py` all follow this, with variations):
1. Batch instances (`BATCH_SIZE = 32`) and prompt the LLM for a JSON array of `{lemma, definition}` concept candidates (schema `lemma+definition`), in English regardless of source text language — this is what gets embedded and matched.
2. Flatten all definitions across the batch into one call to `matcher.match()` (RAG mode) to retrieve `rag_kbest` nearest pictograms per concept, deduplicated up to `rag_max` total candidates.
3. Prompt the LLM again with the candidate pictogram list to produce a final JSON array of `{lemma, picto_id}` (schema `lemma+picto`). In `llm_text2picto_review.py` this step instead reviews/corrects a pre-existing `picto` proposal (looked up via `matcher.lookup()` and injected into the candidate pool) rather than selecting fresh.
4. Validate against the JSON schema (`jsonschema.validate`), assert all returned `picto_id`s are in the candidate set, then append to `processed` and periodically checkpoint to parquet (`save_every`).

All three scripts share this schema/prompt/parse structure almost verbatim (`parse_json()` strips ` ```json ` fences; schemas dict keyed by `lemma+definition`/`lemma+picto`/`evaluation`) — when editing prompts or schemas, check whether the change needs to be mirrored across scripts.

**`llm_backend.py`** — backend abstraction over the LLM:
- `Backend.for_name(name, model, reasoning_parser=...)` dispatches to `VllmBackend`, `TransformersBackend`, or `LlamaCppBackend`.
- Each backend delegates message formatting/output parsing to a `ReasoningParser` (`GptOssParser`, `ChatMLParser`, `Gemma4Parser`), which knows the model family's channel-delimiter format (e.g. gpt-oss's `<|channel|>analysis...<|channel|>final<|message|>`) for both building the prompt and splitting `reasoning` vs. `response` out of the generated tokens.
- JSON-schema-constrained decoding is done by compiling the target schema to an EBNF/xgrammar grammar (`get_grammar()`) that wraps the schema grammar inside a `reasoning` + `answer` grammar matching the reasoning parser's channel format — this is how `--do_rag` structured outputs are enforced without post-hoc retries.
- `inference_batch()` is the hot path used by all three main scripts; `inference()` (single-message) exists mainly for the `__main__` smoke test at the bottom of the file.

**`matcher.py`** — sentence-embedding retrieval over the pictogram lexicon:
- `Matcher.train(definitions.csv, descriptions.csv, model_name=...)` builds mean-pooled embeddings per pictogram ID over lexical units, definitions, and descriptions (TSV lexicon format, e.g. https://github.com/benob/arasaac-lexicon), saved via `torch.save` to a `.pt` file.
- `match(texts, kbest, kind='definition')` embeds query texts and returns top-k nearest pictograms by cosine similarity against the chosen embedding space (`lemma`/`definition`/`description`).
- `lookup(picto_ids)` is the reverse direction: resolves known pictogram IDs back to `{picto_id, lemma, definition}`, used to seed pre-assigned pictograms into the candidate pool (guided/review pipelines).
- Runs on CPU by default even when the LLM runs on GPU (`device='cpu'` in the main scripts) — GPU is reserved for the LLM backend.
- `matcher.pt` is gitignored (all `.pt`, `.json`, `.parquet`, `.sh` files are); fetch via `git lfs install && git lfs fetch && git lfs pull`, or retrain with `python matcher.py train definitions.csv descriptions.csv matcher.pt`.

## Slurm / cluster

- `src/llmtext2picto/launch/launch.slurm` — requires an A100 GPU, loads `cuda/12.8.0` and `python/3.11.5`
- `pull_model.slurm` — downloads a model via `huggingface_hub.snapshot_download` for offline use
- `duplicate.sh` generates `train1.sh` … `train9.sh` shard-launch scripts
- Cluster-specific env vars (`HF_HOME`, `TRANSFORMERS_OFFLINE`, `HF_DATASETS_OFFLINE`) are set inside the Slurm scripts, not globally

## Conventions & quirks

- `disable_progress_bar()` (from `datasets`) is called unconditionally at import time in the main scripts.
- Output is always written as parquet via `datasets.Dataset.to_parquet`.
- The package `llmtext2picto` under `src/` is declared via `[tool.setuptools.packages.find]`, but entrypoint scripts are run directly (not as `python -m llmtext2picto...`) and expect to be invoked from inside `src/llmtext2picto/`.
