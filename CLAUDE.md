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

Two entrypoints in `src/llmtext2picto/`, both correcting a seed sequence (the instance's `picto` field); they **must be run from that directory** (bare imports: `pipeline`, `llm_backend`, `matcher`, `utils`):

- `text2picto_sequential.py` — REPLACE -> ADD -> REMOVE, 3 LLM review calls; reproduces the original seeded pipeline (commit 58fab6b): a failing step drops the instance, no "ne ... plus" guard
- `text2picto_merged.py` — one REVIEW call (3 passes) + the "ne ... plus" guard (`fix_ne_plus`); falls back to the seed when the review output is unusable

Each script's module docstring is the reference description of its system (for the paper). Both have the same `main()` arguments and call `pipeline.run()`.

Example:
```
python text2picto_merged.py output.parquet --model openai/gpt-oss-120b --dataset_path input.json
```

- Input: `dataset_path` (`.parquet`, `.json`, or a HF dataset id), `dataset_split`, `text_column`, `result_column`; instances without `picto` are skipped
- Sharding/resume: `--num_shards`/`--shard` (interleaved for JSON via `[shard::num_shards]`, contiguous `.shard()` for HF datasets), `--resume` + `--save_every N` (skips instance IDs already present in the output parquet)
- Backend: `--backend vllm` (default/fastest), `transformers` (fallback), `llama-cpp` (**not currently functional**)
- `--reasoning_parser gpt-oss` (default), `chatml`, `gemma4` — must match the backend model's actual chat/reasoning format
- `--offline`: sets `HF_HUB_OFFLINE=1`, loads the model from a local `models/` dir instead of the Hub
- `source_language = 'French'` is set in `pipeline.py`

Instance IDs are synthesized as `f'{dataset_path}:{dataset_split}:{index}'` (index after dropping instances without `picto`) and are what `--resume` matches against — don't change dataset_path/split between resumed runs.

## Architecture

**`pipeline.py`** — shared steps and CLI driver:
1. CONCEPTS: the LLM returns a JSON array of `{lemma, definition}` (schema `lemma+definition`), in English regardless of source language.
2. RAG: all definitions of a batch go through one `matcher.match()` call; `rag_kbest` per concept, deduplicated up to `rag_max`.
3. SEED: `matcher.lookup()` resolves the `picto` ids; they are the first sequence and are injected at the head of the candidate pool. Visual descriptions (`descriptions_cleaned.json`) are attached to candidates.
4. `run()` loads data, batches, calls the script's `review(ctx, states)`, writes parquet checkpoints. `Context.generate()` does schema-constrained, temperature-0 batched generation and records per-step timings.

The review prompts live in each script (`replace_picto`/`add_picto`/`remove_picto` in the sequential one, `review_picto` in the merged one); the concepts prompt and the schemas in `pipeline.py`. Outputs must be validated against the JSON schema and every `picto_id` checked against the allowed pool.

**`llm_backend.py`** — backend abstraction over the LLM:
- `Backend.for_name(name, model, reasoning_parser=...)` dispatches to `VllmBackend`, `TransformersBackend`, or `LlamaCppBackend`.
- Each backend delegates message formatting/output parsing to a `ReasoningParser` (`GptOssParser`, `ChatMLParser`, `Gemma4Parser`), which knows the model family's channel-delimiter format (e.g. gpt-oss's `<|channel|>analysis...<|channel|>final<|message|>`) for both building the prompt and splitting `reasoning` vs. `response` out of the generated tokens.
- JSON-schema-constrained decoding is done by compiling the target schema to an EBNF/xgrammar grammar (`get_grammar()`) that wraps the schema grammar inside a `reasoning` + `answer` grammar matching the reasoning parser's channel format — this is how the JSON outputs of every step are enforced without post-hoc retries.
- `inference_batch()` is the hot path used by both scripts; `inference()` (single-message) exists mainly for the `__main__` smoke test at the bottom of the file.

**`matcher.py`** — sentence-embedding retrieval over the pictogram lexicon:
- `Matcher.train(definitions.csv, descriptions.csv, model_name=...)` builds mean-pooled embeddings per pictogram ID over lexical units, definitions, and descriptions (TSV lexicon format, e.g. https://github.com/benob/arasaac-lexicon), saved via `torch.save` to a `.pt` file.
- `match(texts, kbest, kind='definition')` embeds query texts and returns top-k nearest pictograms by cosine similarity against the chosen embedding space (`lemma`/`definition`/`description`).
- `lookup(picto_ids)` is the reverse direction: resolves known pictogram IDs back to `{picto_id, lemma, definition}`, used to resolve the seed sequence.
- Runs on CPU by default even when the LLM runs on GPU (`--matcher_device cpu`) — GPU is reserved for the LLM backend.
- `matcher.pt` is gitignored (all `.pt`, `.json` except `descriptions_cleaned.json`, `.parquet`, `.sh` files are); fetch via `git lfs install && git lfs fetch && git lfs pull`, or retrain with `python matcher.py train definitions.csv descriptions.csv matcher.pt`.

## Conventions & quirks

- `disable_progress_bar()` (from `datasets`) is called unconditionally at import time in `pipeline.py`.
- Output is always written as parquet via `datasets.Dataset.to_parquet`.
- The package `llmtext2picto` under `src/` is declared via `[tool.setuptools.packages.find]`, but entrypoint scripts are run directly (not as `python -m llmtext2picto...`) and expect to be invoked from inside `src/llmtext2picto/`.
