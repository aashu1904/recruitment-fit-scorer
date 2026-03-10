from __future__ import annotations

import json
import os

from schemas import AgentRunLog


class JSONLLogger:
    """
    Append-only JSONL logger for agent runs.
    """

    def __init__(self, log_path: str = "logs/run_logs.jsonl") -> None:
        self.log_path = log_path
        self._ensure_directory()

    def _ensure_directory(self) -> None:
        directory = os.path.dirname(self.log_path)
        if directory and not os.path.exists(directory):
            os.makedirs(directory, exist_ok=True)

    def log_run(self, run_log: AgentRunLog) -> None:
        """
        Serialize the run log as one JSON line.
        """
        record = json.loads(run_log.json())
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

