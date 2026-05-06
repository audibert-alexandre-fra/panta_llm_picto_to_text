from datasets import load_dataset, Dataset, disable_progress_bar

data = Dataset.from_parquet("test.parquet")
print(data.select_columns(['text', 'tokens', 'flags'])[0])