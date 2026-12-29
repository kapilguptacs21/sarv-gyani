import os
import ssl
import sys
from argparse import ArgumentParser
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
import json

import certifi

def load_local_env() -> None:
    env_file = Path(__file__).with_name(".env")
    if not env_file.exists():
        return
    for line in env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


def main() -> None:
    load_local_env()
    parser = ArgumentParser(description="Chat with Sarvam AI")
    parser.add_argument("prompt", nargs="?", default="Hello!", help="Message to send")
    args = parser.parse_args()

    # Sarvam responses may contain Unicode characters (including Indic scripts
    # and emoji), while Windows terminals often default to cp1252.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    api_key = os.environ["SARVAM_API_KEY"]
    payload = json.dumps({
        "model": "sarvam-105b-conversations",
        "messages": [{"role": "user", "content": args.prompt}],
    }).encode("utf-8")
    request = Request(
        "https://api.sarvam.ai/v1/chat/completions",
        data=payload,
        headers={
            "api-subscription-key": api_key,
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urlopen(request, timeout=60, context=ssl.create_default_context(cafile=certifi.where())) as result:
            response = json.loads(result.read().decode("utf-8"))
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Sarvam API HTTP {exc.code}: {detail}") from exc
    except URLError as exc:
        raise RuntimeError(f"Sarvam API connection failed: {exc.reason}") from exc

    print(response["choices"][0]["message"]["content"])


if __name__ == "__main__":
    main()

