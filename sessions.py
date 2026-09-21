"""
Per-session storage for instructions and selected elements.

Each guidance run gets its own JSON file so that two tabs, two users, or a
re-asked question can't overwrite each other's steps.
"""
import os
import re
import uuid

SESSIONS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sessions")

_SAFE_ID = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")


def new_session_id() -> str:
    """Generates an id for a fresh guidance run."""
    return uuid.uuid4().hex


def session_path(session_id: str) -> str:
    """
    Resolves a session id to its JSON file, creating the directory if needed.

    Raises ValueError on anything that isn't a plain id, so a caller-supplied
    value can never escape the sessions directory.
    """
    if not session_id or not _SAFE_ID.match(session_id):
        raise ValueError(f"Invalid session id: {session_id!r}")

    os.makedirs(SESSIONS_DIR, exist_ok=True)
    return os.path.join(SESSIONS_DIR, f"{session_id}.json")
