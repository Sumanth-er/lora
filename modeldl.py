"""Download the base VLM (Qwen2-VL-2B-Instruct, ~4.5 GB)."""

import os
from huggingface_hub import login, snapshot_download

token = os.getenv("HF_TOKEN")
if token:
    login(token=token)

repo_id = "Qwen/Qwen2-VL-2B-Instruct"
local_dir = "./models/Qwen2-VL-2B-Instruct"

snapshot_download(repo_id=repo_id, local_dir=local_dir)

print(f"Model downloaded at: {local_dir}")
