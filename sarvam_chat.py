import os
import sys
from argparse import ArgumentParser
from pathlib import Path

from sarvamai import SarvamAI

# Load SARVAM_API_KEY from the local .env file without an extra dependency.
env_file = Path(__file__).with_name(".env")
if env_file.exists():
    for line in env_file.read_text(encoding="utf-8").splitlines():
        if line.strip().startswith("SARVAM_API_KEY="):
            os.environ.setdefault("SARVAM_API_KEY", line.partition("=")[2].strip().strip("\"'"))
            break

def main() -> None:
    parser = ArgumentParser(description="Chat with Sarvam AI")
    parser.add_argument("prompt", nargs="?", default="Hello!", help="Message to send")
    args = parser.parse_args()

    # Sarvam responses may contain Unicode characters (including Indic scripts
    # and emoji), while Windows terminals often default to cp1252.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    api_key = os.environ["SARVAM_API_KEY"]
    client = SarvamAI(api_subscription_key=api_key)

    response = client.chat.completions_v2(
        model="sarvam-105b-conversations",
        messages=[{"role": "user", "content": args.prompt}],
    )

    print(response.choices[0].message.content)


if __name__ == "__main__":
    main()

