from flask import Flask, request, jsonify
from flask_cors import CORS
import os
import base64
import requests
import asyncio
from dotenv import load_dotenv
from make_instructions import make_instructions
from select_elements import process_instructions_step_by_step
from sessions import new_session_id, session_path
from safety_check import check_page_safety

# Load environment variables from the project root (one level up from dedalus/)
load_dotenv(dotenv_path=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".env"))

app = Flask(__name__)

# A page's element list is the only large thing we accept, and 8 MB is far more
# than any real one needs. Without a cap, a malformed or hostile caller could
# make the server read an unbounded body into memory.
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024

# Only the extension may call this server. Requests from ordinary web pages
# carry the page's own origin and are rejected, so a site the user happens to
# be visiting can't spend their API credits. The extension reaches us from its
# service worker, which sends a chrome-extension:// origin.
EXTENSION_ID = os.getenv("LUME_EXTENSION_ID", "").strip()
ALLOWED_ORIGINS = (
    ["chrome-extension://" + EXTENSION_ID] if EXTENSION_ID else ["chrome-extension://*"]
)
CORS(
    app,
    resources={r"/*": {"origins": ALLOWED_ORIGINS, "methods": ["GET", "POST", "OPTIONS"]}},
    supports_credentials=False,
)


@app.before_request
def block_foreign_origins():
    """
    Rejects web-page callers before any work is done.

    CORS alone is not enough here. It only stops the *browser* handing the
    response back to the page - the request still runs, still calls the model,
    and still spends the user's rate limit. Since this server sits on localhost
    while the extension injects into every site they visit, any page could
    quietly burn their quota. So refuse outright.

    A missing Origin (curl, local scripts) is allowed: browsers always send one
    on cross-origin requests, so its absence means this isn't a web page.
    """
    origin = request.headers.get("Origin")
    if not origin:
        return None

    if EXTENSION_ID:
        allowed = origin == "chrome-extension://" + EXTENSION_ID
    else:
        allowed = origin.startswith("chrome-extension://")

    if allowed:
        return None

    return jsonify({
        "status": "error",
        "message": "This server only accepts requests from the Lume extension.",
    }), 403


SERVER_REVISION = "2026-08-28-token-trimming"
ELEVENLABS_VOICE_ID = "afRmqWOpJ0FcqKoo6gOf"
OPENAI_TTS_VOICE = "nova"


@app.get("/health")
def health():
    """
    Reports which capabilities are configured, so the extension can tell the
    user exactly what is missing instead of failing part-way through a task.
    """
    has_openai = bool(os.getenv("OPENAI_API_KEY"))
    has_groq = bool(os.getenv("GROQ_API_KEY"))
    has_elevenlabs = bool(os.getenv("ELEVENLABS_API_KEY"))

    if has_elevenlabs:
        tts_provider = "elevenlabs"
    elif has_openai:
        tts_provider = "openai"
    else:
        tts_provider = "browser"

    return jsonify({
        "status": "ok",
        "service": "lume",
        # Bump when server behaviour changes, so a stale process is obvious.
        "revision": SERVER_REVISION,
        # Whisper runs on Groq (free) or OpenAI (paid) - either will do.
        "transcription": has_groq or has_openai,
        "instructions": has_groq,      # both agents run on Groq
        "tts_provider": tts_provider,
    }), 200


def _elevenlabs_speech(text, voice_id):
    response = requests.post(
        "https://api.elevenlabs.io/v1/text-to-speech/" + (voice_id or ELEVENLABS_VOICE_ID),
        json={
            "text": text,
            "model_id": "eleven_monolingual_v1",
            "voice_settings": {"stability": 0.5, "similarity_boost": 0.5},
        },
        headers={
            "Accept": "audio/mpeg",
            "Content-Type": "application/json",
            "xi-api-key": os.getenv("ELEVENLABS_API_KEY"),
        },
        timeout=30,
    )
    if response.status_code != 200:
        raise RuntimeError("ElevenLabs failed (%s): %s" % (response.status_code, response.text[:200]))
    return response.content


def _openai_speech(text):
    response = requests.post(
        "https://api.openai.com/v1/audio/speech",
        json={"model": "tts-1", "voice": OPENAI_TTS_VOICE, "input": text},
        headers={
            "Authorization": "Bearer " + str(os.getenv("OPENAI_API_KEY")),
            "Content-Type": "application/json",
        },
        timeout=30,
    )
    if response.status_code != 200:
        raise RuntimeError("OpenAI TTS failed (%s): %s" % (response.status_code, response.text[:200]))
    return response.content


@app.post("/text-to-speech")
def text_to_speech():
    """
    Converts text to speech, preferring ElevenLabs and falling back to OpenAI.

    When neither key is configured we report "unavailable" rather than erroring,
    and the extension speaks with the browser's built-in voice instead. Keys
    stay on the server either way.
    """
    try:
        data = request.get_json(silent=True)
        if not data or not data.get("text"):
            return jsonify({"status": "error", "message": "No text provided"}), 400

        text = data["text"]
        voice_id = data.get("voice_id")

        if os.getenv("ELEVENLABS_API_KEY"):
            provider = "elevenlabs"
        elif os.getenv("OPENAI_API_KEY"):
            provider = "openai"
        else:
            return jsonify({
                "status": "unavailable",
                "message": "No text-to-speech key configured; use the browser voice.",
            }), 200

        print("[TTS] %s: %d chars" % (provider, len(text)))
        try:
            if provider == "elevenlabs":
                audio = _elevenlabs_speech(text, voice_id)
            else:
                audio = _openai_speech(text)
        except Exception as provider_error:
            # Let the extension fall back to the browser voice rather than go silent.
            print("[TTS] %s error: %s" % (provider, provider_error))
            return jsonify({"status": "unavailable", "message": str(provider_error)}), 200

        return jsonify({
            "status": "success",
            "provider": provider,
            "audio": base64.b64encode(audio).decode("utf-8"),
        }), 200

    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500


@app.post("/transcribe")
def transcribe_audio():
    """
    Proxies audio transcription to Whisper, keeping the key server-side.
    """
    try:
        # Groq runs Whisper on a free tier with no credit card, so prefer it.
        # Both speak the same OpenAI-shaped multipart API.
        if os.getenv("GROQ_API_KEY"):
            api_key = os.getenv("GROQ_API_KEY")
            url = "https://api.groq.com/openai/v1/audio/transcriptions"
            model = "whisper-large-v3-turbo"
        elif os.getenv("OPENAI_API_KEY"):
            api_key = os.getenv("OPENAI_API_KEY")
            url = "https://api.openai.com/v1/audio/transcriptions"
            model = "whisper-1"
        else:
            return jsonify({
                "status": "error",
                "message": "No speech-to-text key configured. Add GROQ_API_KEY to .env.",
            }), 500

        if "file" not in request.files:
            return jsonify({"status": "error", "message": "No audio file provided"}), 400

        audio_file = request.files["file"]
        if audio_file.filename == "":
            return jsonify({"status": "error", "message": "No audio file selected"}), 400

        audio_file.seek(0)
        content_type = audio_file.content_type or "audio/webm"

        response = requests.post(
            url,
            headers={"Authorization": "Bearer " + api_key},
            files={"file": (audio_file.filename, audio_file, content_type)},
           data={
    "model": model,
    "response_format": "json",
    "language": request.form.get("language", "en"),
},
timeout=60,
        )

        if response.status_code != 200:
            error_data = {}
            if response.headers.get("content-type", "").startswith("application/json"):
                error_data = response.json()
            message = error_data.get("error", {}).get("message", "Transcription failed")
            return jsonify({"status": "error", "message": message}), response.status_code

        return jsonify({"status": "success", "text": response.json().get("text", "")}), 200

    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

@app.post("/parse")
def run_instructions():
    """
    Agent 1: turns the user's question plus the current page's elements into
    numbered steps. Returns a session_id the caller passes to /select-element.
    """
    try:
        data = request.get_json(silent=True)
        if data is None:
            return jsonify({"status": "error", "message": "Request body must be JSON"}), 400

        if "message" not in data:
            return jsonify({"status": "error", "message": "Missing 'message' field"}), 400

        prompt = data["message"]
        context = data.get("context") or []
        language = data.get("language", "en")
        if not isinstance(context, list):
            return jsonify({
                "status": "error",
                "message": "'context' must be a list of page elements",
            }), 400
        # --- SAFETY CHECK: added to stop guidance on scam/phishing pages ---
        page_url = data.get("url", "")
        page_title = data.get("page_title", "")

        if not page_url:
            return jsonify({
                "status": "error",
                "message": "Missing 'url' field - required for the safety check.",
            }), 400

        safety = check_page_safety(page_url, page_title, context)

        if not safety["is_safe"]:
            return jsonify({
                "status": "blocked",
                "risk_level": safety["risk_level"],
                "message": safety["reason"],
            }), 200
        # --- end safety check ---
        session_id = new_session_id()

        try:
            result = asyncio.run(
    make_instructions(
        prompt,
        context,
        session_path(session_id),
        language
    )
)
        except Exception as async_err:
            return jsonify({
                "status": "error",
                "message": "Make instructions function failed: %s" % async_err,
            }), 500

        return jsonify({"status": "success", "result": result, "session_id": session_id}), 200

    except Exception as e:
        return jsonify({"status": "error", "message": "Unexpected server error: %s" % e}), 500


def _resolve_session(data):
    """Returns the session file for a request, or raises ValueError."""
    session_id = data.get("session_id")
    if not session_id:
        raise ValueError("Missing 'session_id' - call /parse first")
    return session_path(session_id)


@app.post("/select-element")
def select_element():
    """
    Agent 2: picks the element the user should interact with for one step.

    Body: { annotated_html: [...], session_id: "...", step_index: 0 }
    """
    try:
        data = request.get_json(silent=True)
        if data is None:
            return jsonify({"status": "error", "message": "Request body must be JSON"}), 400

        if "annotated_html" not in data:
            return jsonify({"status": "error", "message": "Missing 'annotated_html' field"}), 400

        try:
            instructions_file = _resolve_session(data)
        except ValueError as bad:
            return jsonify({"status": "error", "message": str(bad)}), 400

        try:
            step_index = int(data.get("step_index", 0))
        except (TypeError, ValueError):
            return jsonify({"status": "error", "message": "'step_index' must be a number"}), 400
        if step_index < 0:
            return jsonify({"status": "error", "message": "'step_index' must not be negative"}), 400

        if not isinstance(data["annotated_html"], list):
            return jsonify({
                "status": "error",
                "message": "'annotated_html' must be a list of page elements",
            }), 400

        result = asyncio.run(process_instructions_step_by_step(
            instructions_file, data["annotated_html"], step_index
        ))
        return jsonify({"status": "success", "result": result}), 200

    except Exception as e:
        return jsonify({"status": "error", "message": "Unexpected error: %s" % e}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5001))

    print("")
    print("  Lume server on http://127.0.0.1:%d" % port)
    print("  Keys loaded from .env - check them with: python check_keys.py")
    print("  Edits to these files reload automatically; no restart needed.")
    print("")

    # Loopback only: nothing else on the network can reach these API keys.
    #
    # The reloader is on because this is a local development tool and a stale
    # process silently serving old code is the most confusing failure there is -
    # the symptom is a bug you already fixed appearing to persist. debug stays
    # off so tracebacks are never served to a caller.
    app.run(host="127.0.0.1", port=port, debug=False, use_reloader=True)
