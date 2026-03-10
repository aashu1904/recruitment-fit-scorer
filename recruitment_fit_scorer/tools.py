from __future__ import annotations

from typing import List


def _normalize_strings(values: List[str]) -> List[str]:
    return [v.strip().lower() for v in values if isinstance(v, str) and v.strip()]


def skill_match_tool(candidate_skills: List[str], job_skills: List[str]) -> float:
    """
    Compute percentage overlap between candidate skills and job skills.

    Defined as overlap / len(job_skills) * 100.
    If job_skills is empty, return 100.0.
    """
    job_norm = set(_normalize_strings(job_skills))
    cand_norm = set(_normalize_strings(candidate_skills))

    if not job_norm:
        return 100.0

    overlap = job_norm.intersection(cand_norm)
    score = (len(overlap) / len(job_norm)) * 100.0
    return float(round(score, 2))


def experience_match_tool(candidate_exp: float, required_exp: float) -> float:
    """
    Compute experience match as percentage.

    If required_exp <= 0: 100
    Else min(candidate_exp / required_exp, 1.0) * 100.
    """
    if required_exp <= 0:
        return 100.0

    ratio = max(min(candidate_exp / required_exp, 1.0), 0.0)
    score = ratio * 100.0
    return float(round(score, 2))


def education_match_tool(candidate_degree: str, required_degree: str) -> float:
    """
    Return 100 if normalized degrees match, else 50.
    Empty required_degree yields 100.
    """
    cand = (candidate_degree or "").strip().lower()
    req = (required_degree or "").strip().lower()

    if not req:
        return 100.0

    return 100.0 if cand == req else 50.0


def certification_match_tool(
    candidate_certifications: List[str], job_certifications: List[str]
) -> float:
    """
    Compute certification match as percentage overlap.

    Defined as overlap / len(job_certifications) * 100.
    If no certifications are required, return 100.0.
    """
    job_norm = set(_normalize_strings(job_certifications))
    cand_norm = set(_normalize_strings(candidate_certifications))

    if not job_norm:
        return 100.0

    overlap = job_norm.intersection(cand_norm)
    score = (len(overlap) / len(job_norm)) * 100.0
    return float(round(score, 2))

