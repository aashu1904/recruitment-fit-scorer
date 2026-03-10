from __future__ import annotations

import hashlib
import json
import random
from datetime import datetime
from typing import Callable, Dict, List, Optional

import numpy as np
import pandas as pd

from metrics import compute_run_metrics
from schemas import (
    AgentConfig,
    AgentEvent,
    AgentRunLog,
    AgentState,
    Candidate,
    CandidateResult,
    FitComponents,
    JobDescription,
    ToolCallLog,
    ToolName,
)
from state_machine import StateMachine
from tools import (
    certification_match_tool,
    education_match_tool,
    experience_match_tool,
    skill_match_tool,
)


ToolFunc = Callable[..., float]
StateCallback = Callable[[AgentState, int, int], None]


class RecruitmentAgent:
    """
    Agent that controls the state machine, calls tools, computes scores,
    ranks candidates, and produces a structured run log.
    """

    def __init__(self, config: Optional[AgentConfig] = None) -> None:
        self.config = config or AgentConfig()
        self.state_machine = StateMachine(initial_state=AgentState.START)
        self.tool_registry: Dict[ToolName, ToolFunc] = {
            "skill_match_tool": skill_match_tool,
            "experience_match_tool": experience_match_tool,
            "education_match_tool": education_match_tool,
            "certification_match_tool": certification_match_tool,
        }
        self._setup_determinism()

    def _setup_determinism(self) -> None:
        """
        Configure deterministic behavior via random seeds.
        """
        random.seed(self.config.random_seed)
        np.random.seed(self.config.random_seed)

    def _generate_run_id(self, job: JobDescription, candidates: List[Candidate]) -> str:
        """
        Derive a short run identifier from inputs and timestamp.
        """
        payload = {
            "ts": datetime.utcnow().isoformat(),
            "job": job.dict(),
            "num_candidates": len(candidates),
        }
        digest = hashlib.sha1(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
        return digest[:12]

    def _call_tool(
        self,
        tool_name: ToolName,
        inputs: Dict,
        tool_logs: List[ToolCallLog],
    ) -> float:
        """
        Enforce allowlist, call a tool, and record a ToolCallLog entry.
        """
        if tool_name not in self.config.tool_allowlist:
            raise ValueError(f"Tool '{tool_name}' not allowed by configuration.")

        fn = self.tool_registry[tool_name]
        output = fn(**inputs)

        tool_logs.append(
            ToolCallLog(
                tool_name=tool_name,
                inputs=inputs,
                output=output,
            )
        )
        return float(output)

    def run(
        self,
        job: JobDescription,
        candidates: List[Candidate],
        state_callback: Optional[StateCallback] = None,
    ) -> AgentRunLog:
        """
        Execute one full deterministic agent run and return the structured log.
        """
        run_id = self._generate_run_id(job, candidates)
        timestamp = datetime.utcnow()

        tool_logs: List[ToolCallLog] = []
        messages: List[str] = []

        ordered_states = [
            AgentState.START,
            AgentState.LOAD_DATA,
            AgentState.EXTRACT_REQUIREMENTS,
            AgentState.MATCH_SKILLS,
            AgentState.MATCH_EXPERIENCE,
            AgentState.MATCH_EDUCATION,
            AgentState.CALCULATE_SCORE,
            AgentState.RANK_CANDIDATES,
            AgentState.DISPLAY_RESULTS,
            AgentState.END,
        ]
        total_steps = len(ordered_states)
        step_counter = 0

        def notify(state: AgentState) -> None:
            nonlocal step_counter
            step_counter += 1
            if state_callback is not None:
                state_callback(state, step_counter, total_steps)

        # START -> LOAD_DATA
        if step_counter >= self.config.max_steps:
            raise RuntimeError("Max steps exceeded before starting.")
        notify(AgentState.START)
        self.state_machine.current_state = AgentState.START
        self.state_machine.transition(event=AgentEvent.DATA_LOADED, next_state=AgentState.LOAD_DATA)
        notify(AgentState.LOAD_DATA)
        messages.append(f"[{run_id}] Loaded {len(candidates)} candidates.")

        # LOAD_DATA -> EXTRACT_REQUIREMENTS
        self.state_machine.transition(
            event=AgentEvent.REQUIREMENTS_EXTRACTED,
            next_state=AgentState.EXTRACT_REQUIREMENTS,
        )
        notify(AgentState.EXTRACT_REQUIREMENTS)
        messages.append(f"[{run_id}] Extracted job requirements for scoring.")

        # MATCH_* states: compute per-candidate components using tools
        skill_scores: Dict[str, float] = {}
        exp_scores: Dict[str, float] = {}
        edu_scores: Dict[str, float] = {}
        cert_scores: Dict[str, float] = {}

        # EXTRACT_REQUIREMENTS -> MATCH_SKILLS
        self.state_machine.transition(
            event=AgentEvent.SKILLS_MATCHED,
            next_state=AgentState.MATCH_SKILLS,
        )
        notify(AgentState.MATCH_SKILLS)
        for cand in candidates:
            skill_scores[cand.name] = self._call_tool(
                "skill_match_tool",
                {"candidate_skills": cand.skills, "job_skills": job.skills},
                tool_logs,
            )
        messages.append(f"[{run_id}] Computed skill match for all candidates.")

        # MATCH_SKILLS -> MATCH_EXPERIENCE
        self.state_machine.transition(
            event=AgentEvent.EXPERIENCE_MATCHED,
            next_state=AgentState.MATCH_EXPERIENCE,
        )
        notify(AgentState.MATCH_EXPERIENCE)
        for cand in candidates:
            exp_scores[cand.name] = self._call_tool(
                "experience_match_tool",
                {"candidate_exp": cand.experience, "required_exp": job.experience},
                tool_logs,
            )
        messages.append(f"[{run_id}] Computed experience match for all candidates.")

        # MATCH_EXPERIENCE -> MATCH_EDUCATION
        self.state_machine.transition(
            event=AgentEvent.EDUCATION_MATCHED,
            next_state=AgentState.MATCH_EDUCATION,
        )
        notify(AgentState.MATCH_EDUCATION)
        for cand in candidates:
            edu_scores[cand.name] = self._call_tool(
                "education_match_tool",
                {
                    "candidate_degree": cand.education,
                    "required_degree": job.education,
                },
                tool_logs,
            )
        messages.append(f"[{run_id}] Computed education match for all candidates.")

        # MATCH_EDUCATION -> CALCULATE_SCORE
        self.state_machine.transition(
            event=AgentEvent.SCORE_CALCULATED,
            next_state=AgentState.CALCULATE_SCORE,
        )
        notify(AgentState.CALCULATE_SCORE)

        results: List[CandidateResult] = []
        for cand in candidates:
            cert_scores[cand.name] = self._call_tool(
                "certification_match_tool",
                {
                    "candidate_certifications": cand.certifications,
                    "job_certifications": job.certifications,
                },
                tool_logs,
            )

            skill = skill_scores.get(cand.name, 0.0)
            exp = exp_scores.get(cand.name, 0.0)
            edu = edu_scores.get(cand.name, 0.0)
            cert = cert_scores.get(cand.name, 0.0)

            final = (
                skill * 0.40
                + exp * 0.30
                + edu * 0.20
                + cert * 0.10
            )

            fit = FitComponents(
                skill_match=round(skill, 2),
                experience_match=round(exp, 2),
                education_match=round(edu, 2),
                certification_match=round(cert, 2),
                final_score=round(final, 2),
            )
            results.append(
                CandidateResult(
                    candidate=cand,
                    fit=fit,
                )
            )

        messages.append(f"[{run_id}] Calculated final fit scores for all candidates.")

        # CALCULATE_SCORE -> RANK_CANDIDATES
        self.state_machine.transition(
            event=AgentEvent.CANDIDATES_RANKED,
            next_state=AgentState.RANK_CANDIDATES,
        )
        notify(AgentState.RANK_CANDIDATES)

        df = pd.DataFrame(
            [
                {
                    "name": r.candidate.name,
                    "final_score": r.fit.final_score,
                }
                for r in results
            ]
        )

        if not df.empty:
            df.sort_values(
                by=["final_score", "name"],
                ascending=[False, True],
                inplace=True,
            )
            df["rank"] = df["final_score"].rank(method="first", ascending=False).astype(int)

            rank_map = {row["name"]: int(row["rank"]) for _, row in df.iterrows()}
            for r in results:
                r.rank = rank_map.get(r.candidate.name)

        results.sort(key=lambda r: (-(r.fit.final_score), r.candidate.name))
        messages.append(f"[{run_id}] Ranked candidates by fit score.")

        # RANK_CANDIDATES -> DISPLAY_RESULTS
        self.state_machine.transition(
            event=AgentEvent.RESULTS_DISPLAYED,
            next_state=AgentState.DISPLAY_RESULTS,
        )
        notify(AgentState.DISPLAY_RESULTS)
        messages.append(f"[{run_id}] Prepared results for display.")

        # DISPLAY_RESULTS -> END
        self.state_machine.transition(
            event=AgentEvent.FINISHED,
            next_state=AgentState.END,
        )
        notify(AgentState.END)

        metrics = compute_run_metrics(results)

        run_log = AgentRunLog(
            run_id=run_id,
            timestamp=timestamp,
            job_description=job,
            candidates=candidates,
            state_transitions=self.state_machine.history(),
            tool_calls=tool_logs,
            messages=messages,
            results=results,
            metrics=metrics,
        )
        return run_log

