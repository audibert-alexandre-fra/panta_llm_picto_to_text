from pathlib import Path
import re
from datasets import concatenate_datasets, load_dataset, Dataset, disable_progress_bar
import argparse


def merged_parquet_dataset(name: str) -> None:
    current_path = Path(__file__).parent
    all_file_in_folder = [
        file_name.name for file_name in current_path.iterdir() if re.match(f'{name}_([0-9])*.parquet', str(file_name.name))
    ]
    print(f"Nb files {len(all_file_in_folder)}")
    all_datasets = []
    for path in all_file_in_folder:
        dataset = Dataset.from_parquet(str(path))
        all_datasets.append(dataset)
    merged_dataset = concatenate_datasets(all_datasets)
    print(f" Nb element in the dataset {merged_dataset}")
    merged_dataset.to_parquet(str(current_path /  "merged_dataset" / (name + "picto.parquet")))
    

def set_argparse():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--name",
        type=str,
        help="Name of parquet to Merge"
    )
    return parser.parse_args()


if __name__ == '__main__':
    args = set_argparse()
    merged_parquet_dataset(name=args.name)



