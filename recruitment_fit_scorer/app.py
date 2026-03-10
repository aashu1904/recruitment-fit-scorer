from __future__ import annotations

import json
from typing import List, Optional

import pandas as pd
import streamlit as st

from agent import RecruitmentAgent
from logger import JSONLLogger
from schemas import AgentConfig, AgentState, Candidate, JobDescription
from storage import (
    DEFAULT_CANDIDATE_STORE_PATH,
    clear_candidate_store,
    load_candidate_store,
    upsert_candidate,
)


st.set_page_config(
    page_title="Recruitment Fit Scorer",
    layout="wide",
)

APP_CSS = """
<style>
  .block-container { padding-top: 1.25rem; padding-bottom: 2rem; max-width: 1200px; }

  .rfs-header {
    padding: 1.0rem 1.1rem;
    border-radius: 14px;
    border: 1px solid rgba(120,120,120,0.25);
    background: linear-gradient(135deg,
      rgba(255, 71, 133, 0.20),
      rgba(84, 104, 255, 0.18),
      rgba(0, 212, 255, 0.12),
      rgba(0, 230, 118, 0.12)
    );
    margin-bottom: 1rem;
  }
  .rfs-title { font-size: 1.6rem; font-weight: 750; margin: 0; }
  .rfs-subtitle { margin: 0.35rem 0 0 0; opacity: 0.85; }

  .rfs-card {
    padding: 1.0rem 1.1rem;
    border-radius: 14px;
    border: 1px solid rgba(120,120,120,0.25);
    background: linear-gradient(135deg, rgba(255,255,255,0.04), rgba(255,255,255,0.01));
    margin: 0.6rem 0 1rem 0;
  }

  .rfs-pill {
    display: inline-block;
    padding: 0.18rem 0.55rem;
    border-radius: 999px;
    font-size: 0.8rem;
    font-weight: 700;
    border: 1px solid rgba(255,255,255,0.22);
    background: rgba(255,255,255,0.06);
  }
  .rfs-pill-candidate { background: rgba(0, 212, 255, 0.14); border-color: rgba(0, 212, 255, 0.28); }
  .rfs-pill-recruiter { background: rgba(255, 71, 133, 0.14); border-color: rgba(255, 71, 133, 0.28); }

  div[data-testid="stDataFrame"] { border-radius: 12px; overflow: hidden; }

  /* More colorful primary buttons */
  div.stButton > button {
    border-radius: 12px !important;
    border: 1px solid rgba(120,120,120,0.25) !important;
    background: linear-gradient(135deg, rgba(84, 104, 255, 0.85), rgba(0, 212, 255, 0.70)) !important;
    color: white !important;
    font-weight: 700 !important;
  }
  div.stButton > button:hover {
    filter: brightness(1.05);
    border-color: rgba(0, 212, 255, 0.55) !important;
  }
</style>
"""


def parse_job_description(uploaded_file) -> JobDescription:
    data = json.load(uploaded_file)
    return JobDescription(**data)


def parse_candidates(uploaded_file) -> List[Candidate]:
    data = json.load(uploaded_file)
    if isinstance(data, dict) and "candidates" in data:
        raw_list = data["candidates"]
    elif isinstance(data, list):
        raw_list = data
    else:
        raise ValueError("Candidate JSON must be a list or an object with 'candidates' key.")
    return [Candidate(**item) for item in raw_list]


def _parse_csv_list(text: str) -> List[str]:
    """
    Parse a comma-separated string into a list of non-empty items.
    """
    if not text:
        return []
    return [x.strip() for x in text.split(",") if x.strip()]


def _init_session_state() -> None:
    if "auth_role" not in st.session_state:
        st.session_state.auth_role = None
    if "job_form" not in st.session_state:
        st.session_state.job_form = {
            "skills": "",
            "experience": 1.0,
            "education": "",
            "certifications": "",
        }
    if "candidate_form" not in st.session_state:
        st.session_state.candidate_form = {
            "name": "",
            "skills": "",
            "experience": 0.0,
            "education": "",
            "certifications": "",
        }
    if "candidates_list" not in st.session_state:
        st.session_state.candidates_list = []


def _job_from_session() -> Optional[JobDescription]:
    jf = st.session_state.job_form
    education = (jf.get("education") or "").strip()
    if not education:
        return None
    return JobDescription(
        skills=_parse_csv_list(jf.get("skills", "")),
        experience=float(jf.get("experience", 0.0)),
        education=education,
        certifications=_parse_csv_list(jf.get("certifications", "")),
    )


def _candidates_from_session() -> List[Candidate]:
    out: List[Candidate] = []
    for item in st.session_state.candidates_list:
        out.append(Candidate(**item))
    return out


def render_state_history(run_log):
    st.subheader("State Transition History")
    rows = [
        {
            "Previous State": t.previous_state,
            "Event": t.event,
            "Next State": t.next_state,
            "Timestamp (UTC)": t.timestamp,
        }
        for t in run_log.state_transitions
    ]
    if rows:
        df = pd.DataFrame(rows)
        st.dataframe(df, use_container_width=True)
    else:
        st.info("No state transitions recorded.")


def render_tool_calls(run_log):
    st.subheader("Tool Calls")
    rows = [
        {
            "Tool": tc.tool_name,
            "Inputs": json.dumps(tc.inputs, ensure_ascii=False),
            "Output": tc.output,
            "Timestamp (UTC)": tc.timestamp,
        }
        for tc in run_log.tool_calls
    ]
    if rows:
        df = pd.DataFrame(rows)
        st.dataframe(df, use_container_width=True)
    else:
        st.info("No tool calls recorded.")


def render_ranking(run_log):
    st.subheader("Candidate Ranking")

    if not run_log.results:
        st.info("No candidates to display.")
        return

    rows = [
        {
            "Rank": r.rank,
            "Candidate": r.candidate.name,
            "FitScore": r.fit.final_score,
            "Skill Match (%)": r.fit.skill_match,
            "Experience Match (%)": r.fit.experience_match,
            "Education Match (%)": r.fit.education_match,
            "Certification Match (%)": r.fit.certification_match,
        }
        for r in run_log.results
    ]
    df = pd.DataFrame(rows).sort_values(by="Rank")
    st.table(df.rename(columns={"FitScore": "Fit Score (%)"}))

    st.markdown("**Candidate Ranking (Summary)**")
    for row in df.itertuples(index=False):
        st.write(f"{int(row.Rank)}. {row.Candidate} — {int(round(row.FitScore))}%")

    st.subheader("Fit Score Visualization")
    chart_df = df[["Candidate", "FitScore"]].rename(columns={"FitScore": "Fit Score (%)"}).set_index("Candidate")
    st.bar_chart(chart_df)


def render_metrics(run_log):
    st.subheader("Metrics Dashboard")
    m = run_log.metrics
    if not m:
        st.info("No metrics computed.")
        return

    cols = st.columns(4)
    cols[0].metric("Average Fit Score", f"{m.average_score:.2f}%")
    cols[1].metric("Highest Score", f"{m.highest_score:.2f}%")
    cols[2].metric("Lowest Score", f"{m.lowest_score:.2f}%")
    cols[3].metric("Candidates Evaluated", m.num_candidates)


def main():
    st.markdown(APP_CSS, unsafe_allow_html=True)
    st.markdown(
        """
<div class="rfs-header">
  <div class="rfs-title">Recruitment Fit Scorer</div>
  <div class="rfs-subtitle">Local, deterministic, agentic scoring with full state + tool visibility.</div>
</div>
""",
        unsafe_allow_html=True,
    )

    _init_session_state()

    with st.sidebar:
        st.header("Login")
        current_role = st.session_state.get("auth_role")
        role = st.radio(
            "Select Role",
            options=["Candidate", "Recruiter"],
            index=0 if current_role is None else (0 if current_role == "Candidate" else 1),
        )
        st.session_state.auth_role = role
        if role == "Candidate":
            st.markdown(
                '<div class="rfs-pill rfs-pill-candidate">Role: Candidate</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div class="rfs-pill rfs-pill-recruiter">Role: Recruiter</div>',
                unsafe_allow_html=True,
            )

        st.divider()
        st.header("Configuration")
        seed = st.number_input("Random Seed", value=42, step=1)
        max_steps = st.number_input("Max Steps", value=20, step=1, min_value=5)
        log_path = st.text_input("Log File", value="logs/run_logs.jsonl")
        store_path = st.text_input("Candidate Store File", value=DEFAULT_CANDIDATE_STORE_PATH)

    st.markdown("## Portal")

    # Load persisted candidates for both roles (candidate sees count, recruiter runs scoring).
    persisted_candidates_raw = load_candidate_store(store_path)
    persisted_candidates: List[Candidate] = []
    for c in persisted_candidates_raw:
        try:
            persisted_candidates.append(Candidate(**c))
        except Exception:
            # Skip invalid entries rather than crashing recruiter portal.
            continue

    if st.session_state.auth_role == "Candidate":
        st.markdown(
            """
<div class="rfs-card">
  <div style="font-size:1.15rem; font-weight:700;">Candidate Portal</div>
  <div style="opacity:0.85; margin-top:0.25rem;">Submit your profile. It’s saved locally and becomes available in the Recruiter Portal.</div>
</div>
""",
            unsafe_allow_html=True,
        )

        c1, c2, c3 = st.columns(3)
        c1.metric("Stored candidates", len(persisted_candidates))
        c2.metric("Storage", "Local")
        c3.metric("Scoring", "Deterministic")

        with st.form("candidate_submit_form"):
            st.text_input("Your Name", key="cand_name_submit")
            st.text_input("Your Skills (comma-separated)", key="cand_skills_submit")
            st.number_input("Your Experience (years)", min_value=0.0, step=0.5, key="cand_exp_submit", value=0.0)
            st.text_input("Your Education", key="cand_edu_submit", help="Example: B.Tech")
            st.text_input("Your Certifications (comma-separated, optional)", key="cand_certs_submit")
            submitted = st.form_submit_button("Submit / Update Profile")

        if submitted:
            name = (st.session_state.cand_name_submit or "").strip()
            education = (st.session_state.cand_edu_submit or "").strip()
            if not name:
                st.error("Name is required.")
            elif not education:
                st.error("Education is required.")
            else:
                payload = {
                    "name": name,
                    "skills": _parse_csv_list(st.session_state.cand_skills_submit),
                    "experience": float(st.session_state.cand_exp_submit),
                    "education": education,
                    "certifications": _parse_csv_list(st.session_state.cand_certs_submit),
                }
                try:
                    upsert_candidate(payload, store_path)
                    st.success("Profile saved. Recruiter can now evaluate you.")
                except Exception as e:
                    st.error(f"Failed to save profile: {e}")

        st.subheader("Preview (stored candidates)")
        if persisted_candidates_raw:
            st.dataframe(pd.DataFrame(persisted_candidates_raw), use_container_width=True)
        else:
            st.info("No candidate submissions yet.")

    else:
        st.markdown(
            """
<div class="rfs-card">
  <div style="font-size:1.15rem; font-weight:700;">Recruiter Portal</div>
  <div style="opacity:0.85; margin-top:0.25rem;">Define job requirements, then score and rank all submitted candidates.</div>
</div>
""",
            unsafe_allow_html=True,
        )

        job: Optional[JobDescription] = None

        st.subheader("Job Requirements")
        with st.form("job_requirements_form"):
            st.text_input(
                "Required Skills (comma-separated)",
                key="job_skills_r",
                value=st.session_state.job_form["skills"],
            )
            st.number_input(
                "Required Experience (years)",
                min_value=0.0,
                step=0.5,
                key="job_experience_r",
                value=float(st.session_state.job_form["experience"]),
            )
            st.text_input(
                "Required Education",
                key="job_education_r",
                value=st.session_state.job_form["education"],
            )
            st.text_input(
                "Required Certifications (comma-separated, optional)",
                key="job_certifications_r",
                value=st.session_state.job_form["certifications"],
            )
            save_job = st.form_submit_button("Save Job Requirements")

        if save_job:
            st.session_state.job_form = {
                "skills": st.session_state.job_skills_r,
                "experience": float(st.session_state.job_experience_r),
                "education": st.session_state.job_education_r,
                "certifications": st.session_state.job_certifications_r,
            }
            st.success("Job requirements saved.")

        job = _job_from_session()

        st.divider()
        st.subheader("Candidate Dataset (from submissions)")
        ccol1, ccol2 = st.columns([3, 1])
        with ccol1:
            st.write(f"Candidates available: **{len(persisted_candidates)}**")
        with ccol2:
            if st.button("Clear All Submissions"):
                clear_candidate_store(store_path)
                st.success("Cleared stored candidates. Refreshing...")
                st.rerun()

        if persisted_candidates_raw:
            st.dataframe(pd.DataFrame(persisted_candidates_raw), use_container_width=True)
        else:
            st.warning("No candidate submissions found. Ask candidates to submit via Candidate role.")

        run_button = st.button("Run Agent (Recruiter)")

        if run_button:
            if job is None:
                st.error("Please fill Job Requirements. Education is required.")
                return
            if not persisted_candidates:
                st.error("No candidates available to evaluate yet.")
                return

            config = AgentConfig(max_steps=int(max_steps), random_seed=int(seed))
            agent = RecruitmentAgent(config=config)
            logger = JSONLLogger(log_path=log_path)

            progress_placeholder = st.empty()
            state_placeholder = st.empty()

            def on_state_change(state: AgentState, step: int, total: int) -> None:
                ratio = step / max(total, 1)
                progress_placeholder.progress(ratio)
                state_placeholder.info(f"Current State: **{state}** ({step}/{total})")

            with st.spinner("Running agent..."):
                run_log = agent.run(job=job, candidates=persisted_candidates, state_callback=on_state_change)

            logger.log_run(run_log)

            st.success("Agent run completed.")

            st.markdown(f"**Run ID:** `{run_log.run_id}`")
            if run_log.messages:
                with st.expander("Agent Messages", expanded=False):
                    for msg in run_log.messages:
                        st.write(msg)

            st.header("Results")

            # First show ranking table + chart full-width,
            # then metrics dashboard on a new line for better spacing.
            render_ranking(run_log)
            render_metrics(run_log)

            st.header("Agent Internals")
            internal_col1, internal_col2 = st.columns(2)
            with internal_col1:
                render_state_history(run_log)
            with internal_col2:
                render_tool_calls(run_log)


if __name__ == "__main__":
    main()

