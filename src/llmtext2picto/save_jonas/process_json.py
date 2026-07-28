from datasets import Dataset

from llmtext2picto.utils import save_json


name_dataset = "new_all.parquet"
dataset = Dataset.from_parquet(name_dataset)
all_data = []
for row in dataset:
    all_data.append({"text": row["text"], "pictos_path": row["pictos"]})

save_json("new_llm_rag.json", all_data)