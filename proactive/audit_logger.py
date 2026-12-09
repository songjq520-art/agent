# proactive/audit_logger.py
# 判断日志（decision_log.jsonl）与发送日志（send_log.jsonl）的 append-only 落盘与读取。

from __future__ import annotations

from datetime import datetime
import json
import os
from pathlib import Path
from typing import Any, Callable

from proactive.config_store import to_local_dt


class ProactiveAuditLogger:
    """追加写判断日志与发送日志（JSONL，一行一笔，带尾换行封口）。"""

    def __init__(
        self,
        data_dir: str | Path,
        clock: Callable[[], datetime] | None = None,
        tz_name: str = "Asia/Shanghai",
    ):
        self.data_dir = Path(data_dir)
        self.decision_log_path = self.data_dir / "decision_log.jsonl"
        self.send_log_path = self.data_dir / "send_log.jsonl"
        self._clock = clock
        self._tz_name = tz_name

    def _now_iso(self) -> str:
        raw = self._clock() if self._clock is not None else None
        return to_local_dt(raw, self._tz_name).isoformat(timespec="seconds")

    @staticmethod
    def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        prefix = ""
        if path.exists() and path.stat().st_size > 0:
            with path.open("rb") as fh:
                fh.seek(-1, os.SEEK_END)
                if fh.read(1) != b"\n":
                    prefix = "\n"
        with path.open("a", encoding="utf-8") as fh:
            fh.write(prefix + json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()

    @staticmethod
    def _read_jsonl(path: Path) -> list[dict[str, Any]]:
        if not path.exists():
            return []
        rows: list[dict[str, Any]] = []
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except ValueError:
                continue
            if isinstance(obj, dict):
                rows.append(obj)
        return rows

    def log_decision(self, record: dict[str, Any]) -> dict[str, Any]:
        entry = dict(record)
        entry.setdefault("ts", self._now_iso())
        self._append_jsonl(self.decision_log_path, entry)
        return entry

    def log_send(self, record: dict[str, Any]) -> dict[str, Any]:
        entry = dict(record)
        entry.setdefault("ts", self._now_iso())
        self._append_jsonl(self.send_log_path, entry)
        return entry

    def read_decisions(self) -> list[dict[str, Any]]:
        return self._read_jsonl(self.decision_log_path)

    def read_sends(self) -> list[dict[str, Any]]:
        return self._read_jsonl(self.send_log_path)
