import os
from flask import Flask, render_template, request, jsonify, current_app
import requests
from dotenv import load_dotenv


def query_hf(prompt):
    HF_URL = current_app.config.get("HF_URL")
    HEADERS = current_app.config.get("HEADERS")
    # Local fallback for easier local testing when HF_TOKEN or MODEL missing
    if not current_app.config.get("HF_TOKEN") or not current_app.config.get("MODEL"):
        return "[local-test-reply] HF_TOKEN or MODEL not set."

    payload = {"inputs": prompt, "parameters": {"max_new_tokens": 200}}
    response = requests.post(HF_URL, headers=HEADERS, json=payload)
    return response.json()[0]["generated_text"]


def create_app(test_config=None):
    load_dotenv()

    # Force process-level environment to production for local testing so
    # Flask doesn't enable the debugger via environment variables set elsewhere.
    os.environ["FLASK_ENV"] = "production"
    os.environ["FLASK_DEBUG"] = "0"

    app = Flask(__name__)

    # Load Hugging Face config from environment
    hf_token = os.getenv("HF_TOKEN")
    model = os.getenv("MODEL")
    hf_url = f"https://api-inference.huggingface.co/models/{model}"
    headers = {"Authorization": f"Bearer {hf_token}"}

    app.config.update(
        HF_TOKEN=hf_token,
        MODEL=model,
        HF_URL=hf_url,
        HEADERS=headers,
    )

    # Ensure app config explicitly disables debug and sets production env.
    app.config.setdefault("ENV", "production")
    app.config.setdefault("DEBUG", False)

    # Force non-debug environment for local testing to avoid the Werkzeug debugger output
    # (This helps when environment variables like FLASK_DEBUG are set accidentally.)
    app.config.setdefault("ENV", "production")
    app.config.setdefault("DEBUG", False)

    @app.route("/")
    def index():
        return render_template("index.html")

    @app.route("/chat", methods=["POST"])
    def chat():
        user_msg = request.json.get("message")
        prompt = f"You are a smart banking assistant. User: {user_msg}\nAssistant:"
        bot_reply = query_hf(prompt)
        return jsonify({"reply": bot_reply})

    return app


# Expose a top-level `app` for the Flask CLI to discover
app = create_app()


# ...existing code...
if __name__ == "__main__":
    # Explicitly disable the reloader and debugger to avoid the development-server messages
    app.run(host="127.0.0.1", port=5000, debug=False, use_reloader=False)

