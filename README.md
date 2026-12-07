# FroggyAI 🐸

FroggyAI is a web-based AI chat and coding assistant starter project.

## Features
- Chat interface for general questions and programming help
- SQLite memory store for notes you explicitly save
- Saved memories are included as context in future AI requests
- View and delete saved memories
- Server-side AI API calls; the API key is never sent to the browser

## Memory store

The database is created automatically when the app starts:

`instance/froggyai.db`

It contains a `memories` table. Use the **Memory store** panel in the app to add notes and remove them later. FroggyAI does not silently save every conversation; only notes you deliberately submit in that panel are saved.

## Setup

1. Install Python 3.10 or newer.
2. Create and activate a virtual environment.
3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Copy `.env.example` to `.env` and enter your AI provider's API key and model.
5. Start the app:

   ```bash
   python app.py
   ```

6. Open http://127.0.0.1:5000

## Configuration

- `AI_API_KEY`: secret API key from your chosen provider
- `AI_BASE_URL`: OpenAI-compatible API base URL (defaults to `https://api.openai.com/v1`)
- `AI_MODEL`: model name supported by your provider

Keep `.env` private. It is ignored by Git and must never be committed.

## Privacy and deployment

This starter is designed for local, single-user development. It does not yet include accounts, authentication, or per-user memory separation. Do not expose it publicly or use it for multiple people until authentication and access controls are added. Store only information you are comfortable keeping in the local database.

This project uses an external AI API; it does not train a model from scratch. Provider access and pricing depend on the provider you choose.
