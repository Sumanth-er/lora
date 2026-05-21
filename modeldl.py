from huggingface_hub import snapshot_download, login
import os

# Login to Hugging Face
token = os.getenv("HF_TOKEN")
if token:
    login(token=token)
else:
    try:
        login()  # Interactive login if no token in env
    except Exception as e:
        print(f"Login skipped or failed: {e}")

repo_id = "Qwen/Qwen3-VL-4B-Instruct"   # public model repo
local_dir = "./models/Qwen3-VL-4B-Instruct"

snapshot_download(
    repo_id=repo_id,
    local_dir=local_dir,
    local_dir_use_symlinks=False,
    resume_download=True
)

print("Model downloaded at:", local_dir)