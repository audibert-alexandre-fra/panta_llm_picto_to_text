source .venv/bin/activate
cd src/llmtext2picto
python3 llm_text2picto.py gutenberg.parquet --model openai/gpt-oss-120b --dataset_path gutenberg.json  --do_rag --num_shards 2 --shard 0
python3 llm_text2picto.py gutenberg.parquet --model openai/gpt-oss-120b --dataset_path gutenberg.json  --do_rag --num_shards 2 --shard 1
