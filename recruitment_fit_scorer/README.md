## Recruitment Fit Scorer

Local, deterministic agentic app for scoring candidate–job fit with a Streamlit UI, explicit state machine, and JSONL logging.

### Run locally

```bash
cd recruitment_fit_scorer
python -m venv .venv
.\.venv\Scripts\Activate.ps1  # PowerShell on Windows
pip install -r requirements.txt
streamlit run app.py
```

Then open the URL shown in the terminal (usually `http://localhost:8501`), upload `data/job.json` and `data/candidates.json`, and click **Run Agent**.

