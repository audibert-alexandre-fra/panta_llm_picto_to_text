from llmtext2picto.utils import read_json, save_json
from datasets import load_dataset, Dataset


data_json = read_json("wikihow.json")
print(data_json[0])

data_parquet = Dataset.from_parquet("merged_dataset/wikihowpicto.parquet")

all_text= set(data_parquet["text"])

all_data = []
for data in data_json:
    if not data["text"] in all_text:
        all_data.append(data)

print(f" Nb data {len(all_data)}")
save_json("wikihow_sub.json", data=all_data)