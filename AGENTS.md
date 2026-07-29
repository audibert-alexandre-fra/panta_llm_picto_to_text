# llm_text2picto

Translates French text into pictogram sequences for AAC.

## Setup

- Python 3.11, managed via `uv` (see `pyproject.toml` + `uv.lock`)
- Activate venv: `source .venv/bin/activate`
- Dependencies: `vllm`, `datasets`, `sentence-transformers`, `jsonschema`, `fire`, `instanttensor`

## Entrypoint & running

- Main scripts in `src/llmtext2picto/`:
  - `llm_text2picto.py` — original, uses `fire` CLI (`Fire(main)`)
  - `llm_text2picto_guided.py` — variant that injects pre-assigned pictogram IDs from JSON `picto` field into RAG candidate pool (via `matcher.lookup()`)
- Must be run **from `src/llmtext2picto/`** (relative imports: `llm_backend`, `matcher`, `utils`)
- Example:
  ```
  python llm_text2picto.py output.parquet --model openai/gpt-oss-120b --dataset_path input.json --do_rag
  ```
- Guided variant adds `--log_file` and `--log_level` params. JSON with `"picto": [id1, id2, ...]` seeds the candidate pool but does not force selection.
- Two modes:
  - Default (no `--do_rag`): generate (lemma, definition) → match 1-best via matcher
  - `--do_rag`: generate candidates → retrieve k-best → select sequence in second LLM call
  - `--do_eval`: LLM rates output on 8 criteria (1–5)
- `--resume` + `--save_every N`: saves every N instances; on resume skips already-processed IDs
- `--num_shards` / `--shard`: parallelize across workers (interleaved sharding for JSON, contiguous for HF datasets)
- `--offline`: sets `HF_HUB_OFFLINE=1`, loads model from local `models/` dir
- Backend: `--backend vllm` (default, fastest), `transformers` (fallback), `llama-cpp` (non-functional)
- Reasoning parser: `--reasoning_parser gpt-oss` (default), `chatml`, `gemma4`
- Default input language is French (`source_language = 'French'`)

## Matcher

- `matcher.py` trains (`.pt` file) or runs inference using `sentence-transformers`
- `matcher.lookup(picto_ids)` reverse-resolves pictogram IDs → `{picto_id, lemma, definition}` via the trained lexicon indices
- `matcher.pt` is **gitignored** — obtain via:
  ```
  git lfs install && git lfs fetch && git lfs pull
  ```
  Or train: `python matcher.py train definitions.csv descriptions.csv matcher.pt`
- Runs on CPU by default (`device='cpu'`)
- Requires a TSV lexicon (e.g. https://github.com/benob/arasaac-lexicon)

## Slurm

- `launch/launch.slurm` — requires A100 GPU, loads `cuda/12.8.0`, `python/3.11.5`
- `pull_model.slurm` — downloads model via `huggingface_hub.snapshot_download` to cache dir
- Train shards generated via `duplicate.sh` → `train1.sh` … `train9.sh`
- Environment paths (cluster-specific): `HF_HOME`, `TRANSFORMERS_OFFLINE`, `HF_DATASETS_OFFLINE` set in Slurm scripts

## Conventions & quirks

- `disable_progress_bar()` is called unconditionally in `llm_text2picto.py`
- JSON parsing accepts both raw JSON and markdown-fenced (` ```json … ``` `) — handled by `parse_json()`
- Output is always parquet (via `datasets.Dataset.to_parquet`)
- `BATCH_SIZE = 32` for both LLM and matcher inference
- `.parquet`, `.json`, `.pt`, `.sh` files are all gitignored
- Package `llmtext2picto` under `src/`, declared via `[tool.setuptools.packages.find]` in `pyproject.toml`
- No test suite exists
