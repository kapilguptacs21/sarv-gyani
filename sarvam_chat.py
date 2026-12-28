import os
from pathlib import Path

from sarvamai import SarvamAI

# Load SARVAM_API_KEY from the local .env file without an extra dependency.
env_file = Path(__file__).with_name(".env")
if env_file.exists():
    for line in env_file.read_text(encoding="utf-8").splitlines():
        if line.strip().startswith("SARVAM_API_KEY="):
            os.environ.setdefault("SARVAM_API_KEY", line.partition("=")[2].strip().strip("\"'"))
            break

api_key = os.environ["SARVAM_API_KEY"]
client = SarvamAI(api_subscription_key=api_key)

response = client.chat.completions_v2(
    model="sarvam-105b-conversations",
    messages=[{"role": "user", "content": "Hello!"}],
)

print(response.choices[0].message.content)
