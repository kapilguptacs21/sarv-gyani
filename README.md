# Sarv Gyani

An India-first, multilingual financial decision assistant powered by Sarvam AI.

## Run locally

1. Install dependencies:

   ```powershell
   python -m pip install -r requirements.txt
   ```

2. Copy `.env.example` to `.env` and set `SARVAM_API_KEY`.

3. Start the web app:

   ```powershell
   python sarv-gyani.py
   ```

4. Open <http://127.0.0.1:8000>.

## Streamlit Cloud

In Streamlit Community Cloud, open **App settings → Secrets** and add:

```toml
SARVAM_API_KEY="your_sarvam_api_key_here"
```

Then redeploy the app. The main entrypoint is `sarv-gyani.py`.

## What is implemented

- Seven language choices with fictional, non-celebrity mentor personalities.
- Exactly 10 primary questions, with the financial decision always last.
- Voice-assisted questions using browser text-to-speech and microphone dictation, with Indian language codes and typed-input fallback.
- A Minecraft-inspired stage map: Spawn Point, Resource Mine, Armor Workshop, Crafting Table, and Nether Gate. Each stage must be cleared before the next unlocks.
- Required quest fields with validation, including a debt/no-debt branch so users cannot bypass the core assessment sections.
- Original code-native voxel scenery with block terrain, player, golem, trees, and mob characters; no external game assets are downloaded.
- Deterministic Indian-rupee calculations for savings, debt burden, emergency coverage, liquidity, and estimated net worth.
- Sarvam AI server-side analysis with JSON-only output and Pydantic validation.
- Exactly three scenario cards: best case, average case, and worst case.
- Responsive desktop/mobile UI and a financial disclaimer.

The app does not collect passwords, card numbers, or financial account credentials. The `.env` file is ignored and must never be committed.

## Voice support

Use Chrome or Edge for the best voice experience. On each question, choose **Read question aloud** or select the 🎙️ button beside a field, then allow microphone access when the browser asks. The spoken language follows the selected assessment language. If speech recognition is unavailable, the same fields remain available for typing.
