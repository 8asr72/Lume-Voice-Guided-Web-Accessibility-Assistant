"""
The language model both agents talk to.

Groq is used because it is free without a credit card and fast enough that an
elderly user is not left waiting mid-task. The endpoint is OpenAI-shaped, so
moving to another provider later means changing BASE_URL and the key - the
agents themselves do not need to know.
"""
import asyncio
import json
import logging
import os
import re
import time

import requests

BASE_URL = os.getenv("LUME_LLM_BASE_URL", "https://api.groq.com/openai/v1")

# gpt-oss-120b is the strongest instruction-follower on Groq's free tier, and
# these two agents live or die on following instructions precisely.
DEFAULT_MODEL = os.getenv("LUME_MODEL", "openai/gpt-oss-120b")


class LLMError(RuntimeError):
    """Raised when the model cannot be reached or will not answer."""


# A real page carries far more clickable things than the model needs, and the
# free tier is capped per minute rather than per request. Agent 2 re-sends the
# page for every step, so a fat element list doesn't just risk one oversized
# request - it burns the whole minute's budget several steps in.
MAX_ELEMENTS = int(os.getenv("LUME_MAX_ELEMENTS", "60"))
MAX_ELEMENT_TEXT = int(os.getenv("LUME_MAX_ELEMENT_TEXT", "60"))


def compact_elements(elements, max_elements=None, max_text=None):
    """
    Serialises the page's elements as small as possible without losing meaning.

    Three savings, in order of size: no pretty-printing, no empty fields, and a
    cap on how many elements go at all. Text is clipped too - the distinguishing
    part of a label is almost always at the front.
    """
    max_elements = MAX_ELEMENTS if max_elements is None else max_elements
    max_text = MAX_ELEMENT_TEXT if max_text is None else max_text

    trimmed = []
    for element in (elements or [])[:max_elements]:
        if not isinstance(element, dict):
            continue
        item = {}
        for key, value in element.items():
            if not value:
                continue  # drop empty type/role rather than paying for '""'
            if key == "text" and isinstance(value, str) and len(value) > max_text:
                value = value[:max_text].rstrip()
            item[key] = value
        if item:
            trimmed.append(item)

    dropped = max(0, len(elements or []) - len(trimmed))
    if dropped:
        logging.info("Trimmed %d of %d page elements to fit the token budget",
                     dropped, len(elements))

    return json.dumps(trimmed, ensure_ascii=False, separators=(",", ":"))


# gpt-oss models think before answering, and that thinking is billed against
# max_tokens. Keep the budget generous or the reasoning eats it and `content`
# comes back empty. "low" effort suits both agents - their prompts already spell
# out exactly what to do, so there is little left to deliberate about.
REASONING_EFFORT = os.getenv("LUME_REASONING_EFFORT", "low")


def _retry_after(response):
    """How long Groq wants us to wait, in seconds, or None if it didn't say."""
    header = response.headers.get("retry-after")
    if header:
        try:
            return float(header)
        except ValueError:
            pass
    # Otherwise Groq puts it in the message: "Please try again in 6.5s".
    match = re.search(r"try again in ([0-9.]+)s", response.text)
    if match:
        try:
            return float(match.group(1))
        except ValueError:
            pass
    return None


def complete_sync(prompt, model=None, temperature=0.2, max_tokens=2000, timeout=60,
                  retries=2):
    """
    Sends one prompt and returns the reply text.

    Temperature is low by default: both agents need precision, not creativity.
    Every failure raises LLMError with a message worth showing a user.
    """
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise LLMError("GROQ_API_KEY is not set. Add it to .env and restart the server.")

    model = model or DEFAULT_MODEL

    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if REASONING_EFFORT:
        payload["reasoning_effort"] = REASONING_EFFORT

    try:
        response = requests.post(
            BASE_URL + "/chat/completions",
            headers={
                "Authorization": "Bearer " + api_key,
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=timeout,
        )
    except requests.Timeout:
        raise LLMError("The model took too long to respond. Please try again.")
    except requests.RequestException as e:
        raise LLMError("Could not reach the model: %s" % e)

    if response.status_code == 401:
        raise LLMError("GROQ_API_KEY was rejected. Check it with: python check_keys.py")

    if response.status_code in (413, 429):
        # 429 is "too many tokens this minute", 413 is "this one request is too
        # big". The free tier's per-minute budget produces both. Groq tells us
        # how long to wait, so wait rather than failing in the user's face.
        wait = _retry_after(response)
        if wait is not None and wait <= 30 and retries > 0:
            logging.info("Token budget reached; retrying in %.1fs", wait)
            time.sleep(wait + 0.5)
            return complete_sync(prompt, model=model, temperature=temperature,
                                 max_tokens=max_tokens, timeout=timeout,
                                 retries=retries - 1)
        if response.status_code == 413:
            raise LLMError(
                "This page is too large for the free tier's per-minute limit. "
                "Lower LUME_MAX_ELEMENTS in .env, or wait a minute and retry."
            )
        raise LLMError("Too many requests in the last minute. Please wait a moment.")

    if response.status_code != 200:
        raise LLMError("Model returned %d: %s" % (response.status_code, response.text[:200]))
    try:
        choice = response.json()["choices"][0]
        content = choice["message"]["content"]
    except (KeyError, IndexError, ValueError) as e:
        raise LLMError("Unexpected response shape from the model: %s" % e)

    if not content or not content.strip():
        # Almost always means max_tokens was spent on reasoning before the model
        # got to its answer. Say so, rather than reporting a bare empty reply.
        if choice.get("finish_reason") == "length":
            raise LLMError(
                "The model ran out of room before answering (max_tokens=%d). "
                "Raise max_tokens or lower LUME_REASONING_EFFORT." % max_tokens
            )
        raise LLMError("The model returned an empty response.")

    logging.info("Model %s replied with %d characters", model, len(content))
    return content.strip()


async def complete(prompt, **kwargs):
    """Async wrapper - the HTTP call is blocking, so it runs in a thread."""
    return await asyncio.to_thread(complete_sync, prompt, **kwargs)
