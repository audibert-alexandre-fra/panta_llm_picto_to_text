source .venv/bin/activate
cd src/llmtext2picto
python3 llm_text2picto.py test.parquet --model gpt-oss-120b --dataset_path gute_annotated_filtered.json --do_rag
