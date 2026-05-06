## Translating text to pictograms

Llm_text2picto generates pictograms using a sequence of prompts. It starts from a hugginface dataset or parquet file with a column `text` and adds a column `pictos` with the result. There are two methods:
1) generate a sequence of (lemma, definition) pairs and match them to pictograms using a lexicon containing definitions 
2) generate a set of (lemma, definition) pairs, then retrieve a set of pictogram instances and select the final sequence in a second step
Optionaly, the model may generate an evaluation using a predefined rubric

```
python llm_text2picto.py childes-fra-train_picto.parquet --model openai/gpt-oss-20b --dataset_path childes-fra-train.parquet --do_rag --do_eval
```

Options:
* output_path: str, path for the parquet output file
* model: str = 'openai/gpt-oss-120b', huggingface id
* matcher_model: str = 'matcher.pt',
* dataset_path: str = 'Propicto/propicto-commonvoice', name of huggigface dataset or path to parquet file
* dataset_split: str = 'validation', dataset split
* text_column: str = 'text', column from which text is extracted
* result_column: str = 'pictos', column where the result is stored
* do_rag: bool = False, whether or not to apply the RAG approach (number 2)
* do_eval: bool = False, whether or not to generate a set of ratings
* rag_kbest: int = 3, depth of kbest for RAG (for each lemma, the k most similar pictograms are retrieved)
* resume: bool = False, resume from existing parquet if it exists
* num_shards: int = 1, shard the dataset in n subsets and select one of the subset with shard
* shard: int = 0, select n-th subset if num_shards > 1 (from 0 to n-1)
* save_every: int = 100, save output parquet every n instances (useful for --resume)
* debug: bool = False, add verbose debugging
* reasoning: str = 'low', reasoning profile if the model supports it
* reasoning_parser: str = 'gpt-oss', reasoning parser for the backend
* backend: str = 'vllm', llm backend from ['vllm', 'transformers', 'llama-cpp'], vllm is fastest

Prompts and json schemas are documented at the start of llm_text2picto.py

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
