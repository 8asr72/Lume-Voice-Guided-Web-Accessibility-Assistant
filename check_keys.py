"""
Checks which API keys in .env actually work.

Run this before wondering why Lume is misbehaving - it tells you whether a key
is missing, malformed, out of credit, or fine. Each check is the cheapest call
that still proves authentication, so running it costs nothing meaningful.

    python check_keys.py
"""
import os
import sys

from dotenv import load_dotenv

load_dotenv(dotenv_path=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".env"))

OK = "  [ok]     "
BAD = "  [FAILED] "
SKIP = "  [absent] "


def check_openai():
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        print(SKIP + "OPENAI_API_KEY is not set in .env")
        return False

    import requests
    try:
        r = requests.get(
            "https://api.openai.com/v1/models",
            headers={"Authorization": "Bearer " + key},
            timeout=20,
        )
    except Exception as e:
        print(BAD + "OPENAI_API_KEY could not be checked: %s" % _short(e))
        return False

    if r.status_code == 200:
        print(OK + "OPENAI_API_KEY works")
        return True
    if r.status_code == 401:
        print(BAD + "OPENAI_API_KEY rejected - the key is wrong or was revoked")
    elif r.status_code == 429:
        print(BAD + "OPENAI_API_KEY has no credit (429). The key is valid but every")
        print("           call will fail until the account has a balance.")
    else:
        print(BAD + "OPENAI_API_KEY returned %d: %s" % (r.status_code, r.text[:120]))
    return False


def check_groq():
    key = os.getenv("GROQ_API_KEY")
    if not key:
        print(SKIP + "GROQ_API_KEY is not set in .env")
        return False

    import requests
    try:
        r = requests.get(
            "https://api.groq.com/openai/v1/models",
            headers={"Authorization": "Bearer " + key},
            timeout=20,
        )
    except Exception as e:
        print(BAD + "GROQ_API_KEY could not be checked: %s" % _short(e))
        return False

    if r.status_code != 200:
        print(BAD + "GROQ_API_KEY returned %d: %s" % (r.status_code, r.text[:120]))
        return False

    names = [m.get("id", "") for m in r.json().get("data", [])]
    print(OK + "GROQ_API_KEY works (%d models available)" % len(names))
    whisper = [n for n in names if "whisper" in n.lower()]
    print("           Whisper (voice input): %s" % (", ".join(whisper) if whisper else "NONE FOUND"))
    chat = [n for n in names if "whisper" not in n.lower() and "tts" not in n.lower()]
    if chat:
        print("           Chat models for the agents:")
        for n in sorted(chat)[:8]:
            print("             - %s" % n)
    return True


def check_elevenlabs():
    key = os.getenv("ELEVENLABS_API_KEY")
    if not key:
        print(SKIP + "ELEVENLABS_API_KEY is not set (optional - browser voice will be used)")
        return False

    import requests
    try:
        r = requests.get(
            "https://api.elevenlabs.io/v1/user",
            headers={"xi-api-key": key},
            timeout=20,
        )
    except Exception as e:
        print(BAD + "ELEVENLABS_API_KEY could not be checked: %s" % _short(e))
        return False

    if r.status_code == 200:
        print(OK + "ELEVENLABS_API_KEY works")
        return True
    print(BAD + "ELEVENLABS_API_KEY returned %d" % r.status_code)
    return False


def _short(error):
    text = str(error).strip().replace("\n", " ")
    return text[:160] if text else error.__class__.__name__


if __name__ == "__main__":
    print("")
    print("Checking keys in .env ...")
    print("")
    results = {
        "groq": check_groq(),
        "openai": check_openai(),
        "elevenlabs": check_elevenlabs(),
    }
    print("")

    agents_ok = results["groq"]
    voice_ok = results["openai"] or results["groq"]

    print("Summary")
    print("  Step-by-step help: %s" % ("ready" if agents_ok else "NOT WORKING"))
    print("  Voice input:       %s" % ("ready" if voice_ok else "NOT WORKING"))
    print("  Spoken replies:    ready (falls back to the browser voice)")
    print("")

    sys.exit(0 if (agents_ok and voice_ok) else 1)
