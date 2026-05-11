source .venv/bin/activate
cd src/llmtext2picto
python3 llm_text2picto.py vikidia.parquet --model openai/gpt-oss-120b --dataset_path vikidia.json --shard 2 --num_shards 5
