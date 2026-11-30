"""Download the official InternVideo2 Stage 2 retrieval checkpoint with resume."""
import argparse
from urllib.parse import urlsplit
import os
import time
from pathlib import Path

# Use HTTP range transfers and the local .incomplete file for resumption.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import httpx
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import HfHubHTTPError


REPO = "OpenGVLab/InternVideo2-Stage2_1B-224p-f4"
OFFICIAL = "https://huggingface.co"
CHECKPOINT = "InternVideo2-stage2_1b-224p-f4.pt"
MODEL_ROOT = Path("/media/omnisky/11D1C4300244251B1/xlm/model")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", default="https://hf-mirror.com")
    parser.add_argument("--output-dir", type=Path, default=MODEL_ROOT / REPO.split("/")[-1])
    args = parser.parse_args()

    endpoint = args.endpoint.rstrip("/")
    if endpoint != OFFICIAL:
        # Check the mirror anonymously and keep the account token on the official host.
        try:
            with httpx.Client(timeout=15, follow_redirects=False) as client:
                head = client.head(f"{endpoint}/{REPO}/resolve/main/{CHECKPOINT}")
        except httpx.RequestError:
            head = None
        if head is not None and head.is_redirect:
            location = urlsplit(head.headers.get("location", ""))
            if location.scheme == "https" and location.netloc == "huggingface.co":
                print("Mirror redirects this checkpoint to the official Hugging Face host.", flush=True)
                endpoint = OFFICIAL

    for attempt in range(1, 5):
        try:
            path = hf_hub_download(
                repo_id=REPO,
                filename=CHECKPOINT,
                endpoint=endpoint,
                token=None if endpoint == OFFICIAL else False,
                local_dir=args.output_dir,
            )
        except (HfHubHTTPError, httpx.RequestError, OSError) as error:
            response = getattr(error, "response", None)
            code = getattr(response, "status_code", None)
            if code in {401, 403}:
                parser.exit(1, f"HTTP {code}: verify that your Hugging Face account has accepted "
                               f"the terms for https://huggingface.co/{REPO} and has a read token.\n")
            if attempt == 4 or (code is not None and 400 <= code < 500 and code not in {408, 429}):
                parser.exit(1, f"Download failed: {type(error).__name__} (HTTP {code or 'unavailable'}).\n")
            print(f"Transfer interrupted (attempt {attempt}/4). Retrying from local cache.", flush=True)
            time.sleep(2 ** attempt)
        else:
            print(path)
            return


if __name__ == "__main__":
    main()
