import os

import requests
from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request

load_dotenv()
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 64 * 1024

SYSTEM_PROMPT = """You are FroggyAI, a helpful AI assistant.
You answer general questions and help with programming.
Explain important coding choices and be honest when uncertain."""


@app.get("/")
def home():
    return render_template("index.html")


@app.get("/api/status")
def status():
    configured = bool(os.getenv("AI_API_KEY") and os.getenv("AI_MODEL"))
    return jsonify({"configured": configured})


@app.post("/api/chat")
def chat():
    data = request.get_json(silent=True) or {}
    messages = data.get("messages")
    if not isinstance(messages, list) or not messages:
        return jsonify({"error": "Please send at least one message."}), 400

    safe_messages = []
    for item in messages[-20:]:
        if not isinstance(item, dict):
            continue
        role, content = item.get("role"), item.get("content")
        if role in ("user", "assistant") and isinstance(content, str) and content.strip():
            safe_messages.append({"role": role, "content": content.strip()[:12000]})

    if not safe_messages or safe_messages[-1]["role"] != "user":
        return jsonify({"error": "Your latest message must be a user message."}), 400

    api_key = os.getenv("AI_API_KEY", "").strip()
    base_url = os.getenv("AI_BASE_URL", "https://api.openai.com/v1").strip().rstrip("/")
    model = os.getenv("AI_MODEL", "").strip()
    if not api_key or not model:
        return jsonify({"error": "Setup needed: add AI_API_KEY and AI_MODEL to your .env file."}), 503

    try:
        response = requests.post(
            f"{base_url}/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={"model": model, "messages": [{"role": "system", "content": SYSTEM_PROMPT}] + safe_messages},
            timeout=90,
        )
        response.raise_for_status()
        answer = response.json()["choices"][0]["message"]["content"]
        if not isinstance(answer, str):
            raise ValueError("Unexpected AI response")
        return jsonify({"reply": answer})
    except requests.Timeout:
        return jsonify({"error": "The AI provider took too long to respond. Please try again."}), 504
    except requests.RequestException:
        return jsonify({"error": "Could not reach the AI provider. Check your API settings."}), 502
    except (KeyError, IndexError, ValueError, TypeError):
        return jsonify({"error": "The AI provider returned an unexpected response."}), 502


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.getenv("PORT", "5000")), debug=False)
