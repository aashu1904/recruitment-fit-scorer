from __future__ import annotations

import json
import os
from datetime import datetime
from typing import Any, Dict, List


DEFAULT_CANDIDATE_STORE_PATH = os.path.join("data", "candidate_submissions.json")


def _ensure_parent_dir(path: str) -> None:
    parent = os.path.dirname(path)
    if parent and not os.path.exists(parent):
        os.makedirs(parent, exist_ok=True)


def load_candidate_store(path: str = DEFAULT_CANDIDATE_STORE_PATH) -> List[Dict[str, Any]]:
    """
    Load candidate submissions from a local JSON file.
    Returns a list of candidate dicts (schemas.Candidate compatible).
    """
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    if isinstance(raw, dict) and "candidates" in raw:
        raw = raw["candidates"]
    if not isinstance(raw, list):
        return []
    return [x for x in raw if isinstance(x, dict)]


def save_candidate_store(candidates: List[Dict[str, Any]], path: str = DEFAULT_CANDIDATE_STORE_PATH) -> None:
    """
    Save candidate submissions to a local JSON file.
    """
    _ensure_parent_dir(path)
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"updated_at_utc": datetime.utcnow().isoformat(), "candidates": candidates}, f, indent=2)


def upsert_candidate(candidate: Dict[str, Any], path: str = DEFAULT_CANDIDATE_STORE_PATH) -> List[Dict[str, Any]]:
    """
    Insert or replace a candidate by name (case-insensitive).
    Returns the updated candidate list.
    """
    name = str(candidate.get("name", "")).strip()
    if not name:
        raise ValueError("Candidate 'name' is required.")

    existing = load_candidate_store(path)
    name_l = name.lower()
    updated: List[Dict[str, Any]] = []
    replaced = False
    for c in existing:
        c_name = str(c.get("name", "")).strip()
        if c_name.lower() == name_l:
            updated.append(candidate)
            replaced = True
        else:
            updated.append(c)
    if not replaced:
        updated.append(candidate)

    save_candidate_store(updated, path)
    return updated


def clear_candidate_store(path: str = DEFAULT_CANDIDATE_STORE_PATH) -> None:
    save_candidate_store([], path)

