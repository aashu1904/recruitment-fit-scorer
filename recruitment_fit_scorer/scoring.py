from __future__ import annotations

from typing import Tuple

from schemas import Candidate, JobDescription, FitComponents
from tools import (
    certification_match_tool,
    education_match_tool,
    experience_match_tool,
    skill_match_tool,
)


SKILL_WEIGHT = 0.40
EXPERIENCE_WEIGHT = 0.30
EDUCATION_WEIGHT = 0.20
CERTIFICATION_WEIGHT = 0.10


def compute_fit_components(candidate: Candidate, job: JobDescription) -> FitComponents:
    """
    Compute all component scores and final weighted fit score for a candidate.
    """
    skill_score = skill_match_tool(candidate_skills=candidate.skills, job_skills=job.skills)
    exp_score = experience_match_tool(candidate_exp=candidate.experience, required_exp=job.experience)
    edu_score = education_match_tool(candidate_degree=candidate.education, required_degree=job.education)
    cert_score = certification_match_tool(
        candidate_certifications=candidate.certifications,
        job_certifications=job.certifications,
    )

    final = (
        skill_score * SKILL_WEIGHT
        + exp_score * EXPERIENCE_WEIGHT
        + edu_score * EDUCATION_WEIGHT
        + cert_score * CERTIFICATION_WEIGHT
    )

    return FitComponents(
        skill_match=round(skill_score, 2),
        experience_match=round(exp_score, 2),
        education_match=round(edu_score, 2),
        certification_match=round(cert_score, 2),
        final_score=round(final, 2),
    )


def compute_fit_score(candidate: Candidate, job: JobDescription) -> Tuple[float, FitComponents]:
    """
    Convenience wrapper returning final score and all components.
    """
    components = compute_fit_components(candidate, job)
    return components.final_score, components

