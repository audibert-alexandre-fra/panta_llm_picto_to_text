## Translating text to pictograms

The scripts translate French sentences into ARASAAC pictogram sequences for Augmentative and
Alternative Communication (AAC) by correcting a proposed (seed) sequence. Each input instance
has a `text` field and a `picto` field (list of ARASAAC ids, the seed); the output parquet adds
a `pictos` column with the corrected sequence.

Two systems, which share the first steps (`src/llmtext2picto/pipeline.py`):
1. CONCEPTS: the LLM lists (lemma, definition) concepts for the text, in English;
2. RAG: the matcher retrieves the closest pictograms for each concept;
3. SEED: the `picto` field is the first sequence; its ids are added to the candidates.

They differ in how the seed is corrected, using the candidates' definitions and visual
descriptions (`descriptions_cleaned.json`):
* `text2picto_sequential.py`: REPLACE -> ADD -> REMOVE, one LLM call per operation;
* `text2picto_merged.py`: one REVIEW call doing the three passes, followed by a rule that
  renders "ne ... plus" as a single negation pictogram. About twice as fast.

The docstring at the top of each script describes the system in detail.

## Command line usage

Setup (Python 3.11, `uv`), then fetch `matcher.pt` with git-lfs (see Matcher below):
```
uv sync
source .venv/bin/activate
cd src/llmtext2picto        # the scripts must be run from this directory
```

Input: a `.json` file (list of objects), a `.parquet` file or a huggingface dataset id. Each
instance needs a `text` field and a seed `picto` field; instances without `picto` are skipped.
```
[
  {"text": "avez-vous très mal au ventre ?", "picto": [32761, 7307, 28765, 7217]},
  ...
]
```

Merged system (one review call, "ne ... plus" rule):
```
python text2picto_merged.py output_merged.parquet \
    --dataset_path input.json \
    --model openai/gpt-oss-120b
```

Sequential system (REPLACE -> ADD -> REMOVE):
```
python text2picto_sequential.py output_sequential.parquet \
    --dataset_path input.json \
    --model openai/gpt-oss-120b
```

Both scripts take the same options. Common variants:
```
# huggingface dataset instead of a local file
python text2picto_merged.py out.parquet --dataset_path Propicto/propicto-commonvoice --dataset_split train

# long run: checkpoint every 10 batches and resume after an interruption (same dataset_path/split)
python text2picto_merged.py out.parquet --dataset_path input.json --resume --save_every 10

# split the data over 4 jobs/GPUs (here job 0), one output file per shard
python text2picto_merged.py out_0.parquet --dataset_path input.json --num_shards 4 --shard 0

# model stored locally in src/llmtext2picto/models/<model>, no Hub access
python text2picto_merged.py out.parquet --dataset_path input.json --offline

# other model family: the reasoning parser must match its chat format
python text2picto_merged.py out.parquet --dataset_path input.json --model <model> --reasoning_parser chatml

# without vLLM (slower)
python text2picto_merged.py out.parquet --dataset_path input.json --backend transformers
```

Read the result:
```
python -c "import pandas as pd; print(pd.read_parquet('output_merged.parquet')[['text', 'tokens', 'pictos']])"
```

Options (both scripts, see `python text2picto_merged.py --help`):
* output_path: str, parquet output file
* model: str = 'openai/gpt-oss-120b', huggingface id
* matcher_model: str = 'matcher.pt'; matcher_device: str = 'cpu' (the GPU is kept for the LLM)
* descriptions_path: str = None, visual descriptions (defaults to `descriptions_cleaned.json` at the repo root)
* dataset_path: str, `.json` or `.parquet` file, or huggingface dataset id; dataset_split: str = 'train'
* text_column: str = 'text'; result_column: str = 'pictos'
* rag_kbest: int = 5, pictograms retrieved per concept; rag_max: int = 100, candidates per sentence
* batch_size: int = 32
* resume: bool = False, skip the instances already in the output file; save_every: int = 10 batches
* num_shards: int = 1, shard: int = 0, process one subset of the dataset
* reasoning: str = 'low'; reasoning_parser: str = 'gpt-oss' ('chatml', 'gemma4')
* backend: str = 'vllm' ('transformers', 'llama-cpp' is not functional)
* max_length: int = 16384; gpu_memory_utilization: float = 0.95
* offline: bool = False, load the model from `src/llmtext2picto/models/<model>`
* debug / log_file / log_level: logging

Output columns: the input columns, `pictos`, `tokens` (lemmas of the final sequence), `id`
(`dataset_path:split:index`, used by `--resume`), `trace` (JSON, the sequence after each step),
`flags` and `classe`.

Prompts and JSON schemas are at the start of each script (concepts prompt in `pipeline.py`).

## LLM backend

llm_backend handles inference with reasoning and a JSON schema with xgrammar.

Supported backends:
- vllm, fastest but not for older hardware
- transformers, most compatible
- (not functional right now) llama-cpp, can use GGUF and run on older hardware

Example:
```
llm = Backend.for_name('vllm', 'openai/gpt-oss-20b', reasoning_parser='gpt-oss') 

messages = [{'role': 'user', 'content': 'How hot is the sun? Give a short answer.'}]

with llm:
  reasoning, response = llm.inference(messages)
  print('REASONING:', reasoning)
  print('RESPONSE:', response)

  schema = {
    "type": "object",
    "properties": {
      "answer": {
        "type": "string"
      },
      "confidence": {
        "type": "number",
        "minimum": 0,
        "maximum": 1
      }
    },
    "required": ["answer", "confidence"],
    "additionalProperties": False
  }

  reasoning, response = llm.inference(messages, schema)
  print('REASONING:', reasoning)
  print('RESPONSE:', response)
```

## Matcher

The matcher uses a text embedder to find pictograms closest in terms of definition or depiction. Requires a lexicon such as https://github.com/benob/arasaac-lexicon.

Retrive model `matcher.pt` with git-lfs:
```
git lfs install
git lfs fetch
git lfs pull
```

Or retrain it from scratch:
```
python matcher.py train definitions.csv descriptions.csv matcher.pt
```

Use the model:
```
matcher = Matcher("matcher.pt")
for result in matcher.match(["apple: firm and sweet fruit with a green, yellow or red skin"]):
  print(json.dumps(result, indent=2))
```
