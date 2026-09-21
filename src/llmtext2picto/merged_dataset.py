from pathlib import Path
import re
from datasets import concatenate_datasets, Dataset
import argparse


def merged_parquet_dataset(name: str, block_size: int = 5) -> None:
    current_path = Path(__file__).parent
    output_dir = current_path / "merged_dataset"
    output_dir.mkdir(exist_ok=True)

    pattern = re.compile(rf'{re.escape(name)}_([0-9]+)_grammar\.parquet')
    shard_files = []
    for file_path in current_path.iterdir():
        match = pattern.fullmatch(file_path.name)
        if match:
            shard_files.append((int(match.group(1)), file_path))
    shard_files = [file_path for _, file_path in sorted(shard_files)]
    print(f"Nb files {len(shard_files)}")

    blocks = [shard_files[i:i + block_size] for i in range(0, len(shard_files), block_size)]
    for block_index, block_files in enumerate(blocks):
        merged_dataset = concatenate_datasets([Dataset.from_parquet(str(path)) for path in block_files])
        if len(blocks) == 1:
            output_path = output_dir / (name + "picto.parquet")
        else:
            output_path = output_dir / f"{name}_block{block_index}picto.parquet"
        print(f"Block {block_index}: {len(block_files)} files, {len(merged_dataset)} elements -> {output_path.name}")
        merged_dataset.to_parquet(str(output_path))


def set_argparse():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--name",
        type=str,
        help="Name of parquet to Merge"
    )
    parser.add_argument(
        "--block_size",
        type=int,
        default=5,
        help="Number of parquet files merged into each output file"
    )
    return parser.parse_args()


if __name__ == '__main__':
    args = set_argparse()
    merged_parquet_dataset(name=args.name, block_size=args.block_size)
