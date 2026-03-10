from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class Candidate(BaseModel):
    name: str
    skills: List[str]
    experience: float = Field(..., description="Years of relevant experience")
    education: str
    certifications: List[str] = Field(default_factory=list)


class JobDescription(BaseModel):
    skills: List[str]
    experience: float = Field(..., description="Minimum years of required experience")
    education: str
    certifications: List[str] = Field(default_factory=list)


class AgentState(str, Enum):
    START = "START"
    LOAD_DATA = "LOAD_DATA"
    EXTRACT_REQUIREMENTS = "EXTRACT_REQUIREMENTS"
    MATCH_SKILLS = "MATCH_SKILLS"
    MATCH_EXPERIENCE = "MATCH_EXPERIENCE"
    MATCH_EDUCATION = "MATCH_EDUCATION"
    CALCULATE_SCORE = "CALCULATE_SCORE"
    RANK_CANDIDATES = "RANK_CANDIDATES"
    DISPLAY_RESULTS = "DISPLAY_RESULTS"
    END = "END"


class AgentEvent(str, Enum):
    DATA_LOADED = "DATA_LOADED"
    REQUIREMENTS_EXTRACTED = "REQUIREMENTS_EXTRACTED"
    SKILLS_MATCHED = "SKILLS_MATCHED"
    EXPERIENCE_MATCHED = "EXPERIENCE_MATCHED"
    EDUCATION_MATCHED = "EDUCATION_MATCHED"
    SCORE_CALCULATED = "SCORE_CALCULATED"
    CANDIDATES_RANKED = "CANDIDATES_RANKED"
    RESULTS_DISPLAYED = "RESULTS_DISPLAYED"
    FINISHED = "FINISHED"
    ERROR = "ERROR"


class StateTransition(BaseModel):
    previous_state: AgentState
    event: AgentEvent
    next_state: AgentState
    timestamp: datetime = Field(default_factory=datetime.utcnow)


ToolName = Literal[
    "skill_match_tool",
    "experience_match_tool",
    "education_match_tool",
    "certification_match_tool",
]


class ToolCallLog(BaseModel):
    tool_name: ToolName
    inputs: Dict[str, Any]
    output: Any
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class FitComponents(BaseModel):
    skill_match: float
    experience_match: float
    education_match: float
    certification_match: float
    final_score: float


class CandidateResult(BaseModel):
    candidate: Candidate
    fit: FitComponents
    rank: Optional[int] = None


class RunMetrics(BaseModel):
    average_score: float
    highest_score: float
    lowest_score: float
    num_candidates: int


class AgentConfig(BaseModel):
    max_steps: int = 20
    random_seed: int = 42
    tool_allowlist: List[ToolName] = Field(
        default_factory=lambda: [
            "skill_match_tool",
            "experience_match_tool",
            "education_match_tool",
            "certification_match_tool",
        ]
    )


class AgentRunLog(BaseModel):
    run_id: str
    timestamp: datetime
    job_description: JobDescription
    candidates: List[Candidate]
    state_transitions: List[StateTransition] = Field(default_factory=list)
    tool_calls: List[ToolCallLog] = Field(default_factory=list)
    messages: List[str] = Field(default_factory=list)
    results: List[CandidateResult] = Field(default_factory=list)
    metrics: Optional[RunMetrics] = None

