"""
Checks whether the page Lume is about to generate instructions for looks
safe, before Agent 1 ever writes a step.

Two layers, either can block:
  1. Heuristics - no LLM call, catches obvious red flags for free.
  2. An LLM judgment call - looks at the URL and the page's visible elements
     together and decides if this looks like a phishing/scam page.
"""
import json
import logging
import re
from urllib.parse import urlparse

from llm import complete_sync, compact_elements

# Domains we trust outright - skip the LLM call entirely for speed and cost.
# Add any government/bank/service sites your users commonly rely on.
TRUSTED_DOMAINS = {
    "google.com", "gmail.com", "youtube.com",
    "microsoft.com", "outlook.com", "live.com",
    "apple.com", "icloud.com",
    "amazon.com", "amazon.in",
    "irs.gov", "ssa.gov", "usa.gov", "medicare.gov",
    "india.gov.in", "uidai.gov.in", "incometax.gov.in",
}

# Common lookalike substitutions scammers use for well-known brands.
SUSPICIOUS_DOMAIN_PATTERNS = [
    r"paypa1", r"g00gle", r"micros0ft", r"arnaz[o0]n", r"faceb00k",
    r"secure-?login", r"account-?verify", r"verify-?account",
    r"update-?billing", r"confirm-?identity",
]
SAFETY_CACHE = {}


def _domain_of(url: str) -> str:
    try:
        host = urlparse(url).netloc.lower()
        return host[4:] if host.startswith("www.") else host
    except Exception:
        return ""


def _heuristic_check(url: str) -> dict | None:
    """
    Returns a verdict if the heuristics are confident, or None if it's
    inconclusive and should be handed to the LLM instead.
    """
    domain = _domain_of(url)

    if not domain:
        return {"is_safe": False, "risk_level": "suspicious",
                "reason": "Could not determine the website's address."}

    for trusted in TRUSTED_DOMAINS:
        if domain == trusted or domain.endswith("." + trusted):
            return {"is_safe": True, "risk_level": "safe",
                    "reason": "Recognized trusted website."}

    for pattern in SUSPICIOUS_DOMAIN_PATTERNS:
        if re.search(pattern, domain):
            return {"is_safe": False, "risk_level": "dangerous",
                    "reason": "This address looks like a fake copy of a well-known site."}

    if not url.lower().startswith("https://"):
        return {"is_safe": False, "risk_level": "suspicious",
                "reason": "This page is not using a secure connection."}

    return None  # let the LLM decide


def _llm_check(url: str, page_title: str, elements: list) -> dict:
    elements_json = compact_elements(elements, max_elements=40, max_text=40)

    prompt = f"""You are a scam and phishing detector protecting an elderly user.

PAGE ADDRESS: {url}
PAGE TITLE: {page_title}
VISIBLE BUTTONS/LINKS/FIELDS ON THE PAGE:
{elements_json}

Decide if this page is SAFE, SUSPICIOUS, or DANGEROUS.

DANGEROUS signs:
- Address is a misspelled or lookalike version of a known brand or bank
- Page asks for OTP, full card number, password, or ID number together with urgent language
- Countdown timers, "you have won", "claim now", "account suspended" pressure tactics
- The address does not match what the page claims to be

SUSPICIOUS signs:
- Unfamiliar site asking for personal or payment information
- No clear connection between the page's purpose and its address

SAFE:
- Ordinary browsing, or a legitimate site whose address matches its purpose

Respond with ONLY a JSON object, nothing else:
{{"risk_level": "safe" | "suspicious" | "dangerous", "reason": "one short sentence a non-technical elderly user can understand"}}"""

    try:
        raw = complete_sync(prompt, max_tokens=300, temperature=0.0).strip()
    except Exception as e:
        logging.error("Safety check LLM call failed: %s", e)
        # Fail closed: if we can't check, don't call it safe.
        return {"is_safe": False, "risk_level": "suspicious",
                "reason": "Could not verify this page right now. Please be careful."}

    if raw.startswith("```"):
        lines = raw.splitlines()
        raw = "\n".join(lines[1:-1]) if len(lines) > 2 else raw

    try:
        parsed = json.loads(raw)
        risk = parsed.get("risk_level", "suspicious")
        reason = parsed.get("reason", "This page could not be fully verified.")
    except Exception:
        logging.error("Safety check got an unparseable response: %s", raw[:200])
        return {"is_safe": False, "risk_level": "suspicious",
                "reason": "Could not verify this page right now. Please be careful."}

    return {"is_safe": risk == "safe", "risk_level": risk, "reason": reason}


def check_page_safety(url: str, page_title: str, elements: list) -> dict:
    """
    Single entry point. Returns:
        {"is_safe": bool, "risk_level": "safe"|"suspicious"|"dangerous", "reason": str}
    """
    verdict = _heuristic_check(url)
    if verdict is not None:
        logging.info("Safety check (heuristic) %s -> %s", url, verdict["risk_level"])
        return verdict

    cache_key = (url, page_title or "")

    if cache_key in SAFETY_CACHE:
        logging.info("Safety check cache hit %s", url)
        return SAFETY_CACHE[cache_key]

    verdict = _llm_check(url, page_title or "", elements)
    SAFETY_CACHE[cache_key] = verdict

    logging.info("Safety check (LLM) %s -> %s", url, verdict["risk_level"])
    return verdict