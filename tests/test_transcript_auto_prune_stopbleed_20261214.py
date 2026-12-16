# 止血（2026-12-14 示例用户 点选“先止血，关掉自动清原文”）：
# 启动路径默认绝不自动 prune/摘要/清空 transcripts 原文；
# 保留期口径未定前，只留显式 manual=True 的手动入口。
# 全部虚构临时数据，假摘要器计数，零真 API。
import json
import time
from datetime import datetime, timedelta, timezone

import web.server as server_module
from memory.conversation_transcript import TRANSCRIPT_FULL_DAYS, TranscriptStore
from web.server import ChatState


class _FakeSummaryStore:
    def __init__(self):
        self.calls = 0

    def summarizer(self, turns, previous_summary=None):
        self.calls += 1
        time.sleep(2)  # 若启动路径真调模型，会被它堵住
        return "假摘要"

    def get_conversation(self, conv_id):
        if conv_id == "conv_existing":
            return {"summary": "现成摘要"}
        return None


def _state_with_overdue(tmp_path):
    store = TranscriptStore(directory=tmp_path / "transcripts")
    old = datetime.now(timezone.utc) - timedelta(days=TRANSCRIPT_FULL_DAYS + 5)
    paths = {}
    for conv_id in ("conv_model", "conv_existing"):
        store.append(conv_id, "虚构旧对话", [
            {"role": "user", "content": "虚构原文一"},
            {"role": "assistant", "content": "虚构原文二"},
        ])
        path = tmp_path / "transcripts" / f"{conv_id}.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        data["updated_at"] = old.isoformat(timespec="microseconds").replace("+00:00", "Z")
        path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        paths[conv_id] = path
    state = ChatState.__new__(ChatState)
    state._transcript_store = store
    state.summary_store = _FakeSummaryStore()
    return state, paths


def test_startup_default_never_auto_prunes_or_calls_model(tmp_path):
    state, paths = _state_with_overdue(tmp_path)
    before = {k: p.read_bytes() for k, p in paths.items()}
    started = time.monotonic()
    # 启动流程调用的就是这个无参默认路径（web/server.py main）。
    assert state.prune_transcripts() == []
    assert time.monotonic() - started < 1.0
    assert state.summary_store.calls == 0
    assert {k: p.read_bytes() for k, p in paths.items()} == before
    for conv_id in paths:
        got = state.transcript_store.get(conv_id)
        assert got["status"] == "full"
        assert len(got["messages"]) == 2
    assert server_module.TRANSCRIPT_AUTO_PRUNE_ENABLED is False


def test_explicit_manual_entry_still_available(tmp_path):
    state, _ = _state_with_overdue(tmp_path)
    state.summary_store.summarizer = lambda turns, previous_summary=None: "假摘要"
    actions = state.prune_transcripts(manual=True)
    assert sorted(a["conv_id"] for a in actions) == ["conv_existing", "conv_model"]
