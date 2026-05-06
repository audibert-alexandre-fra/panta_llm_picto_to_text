from huggingface_hub import snapshot_download

snapshot_download(
    repo_id='openai/gpt-oss-120b',
    local_dir="./models/gpt-oss-120b",
)