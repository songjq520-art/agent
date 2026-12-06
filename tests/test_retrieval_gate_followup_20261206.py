# tests/test_retrieval_gate_followup_20261206.py（A+B 根治第 2 包：A5+A4）
# 作用：验证两件事——
#   A5 检索加门：问答主链路每轮只检索一次（web 的 ask 和 run_question
#     以前各搜一次、reinforce 记两次）；search 结果加相关性阈值门，
#     低分候选不注入、全低分时不拼记忆块；记忆块模板里的“定投”样板句
#     已中性化（不许再拿 BOOS 的具体事务当样板）。
#   A4 短句接上文：每轮先分类（new_task/followup_delta/
#     followup_question/chitchat），followup 时用小模型把短句改写成
#     自包含句——检索和路由用改写句、历史存原句；模型不可用/改写离谱
#     时静默降级用原句。事故回归：上文聊“权限扩大/试第二条（只读探测
#     工作区外）”，BOOS 说“帮我扩大范围”必须被判 followup 并接住上文，
#     不许再判成新任务答非所问。
# 全部离线：模型调用用假 caller / 假 HTTP 响应，不联网、不花钱。

from unittest.mock import Mock, patch

import pytest

import main as main_module
from config import BudgetTracker
from main import _memory_block, retrieve_memory_context, run_question
from tools import followup_rewrite as fw
from web.server import ChatState


# ---------- 共用假件 ----------


class CountingStore:
    """计数假记忆库：记 search / note_context 的调用，供核对“每轮只检索一次”。

    memories 是 search() 固定返回的记忆列表（每项带 score，和真实
    SQLiteStore.search 的返回形状一致）。
    """

    def __init__(self, memories=None):
        self.memories = list(memories or [])
        self.search_calls = []  # 每项 {"query", "reinforce", "turn_id"}
        self.note_context_calls = 0
        self.saved_turns = []

    def search(self, query, top_k=5, reinforce=False, turn_id=None):
        self.search_calls.append(
            {"query": query, "reinforce": bool(reinforce), "turn_id": turn_id}
        )
        return [dict(m) for m in self.memories[:top_k]]

    def note_context(self, memories):
        self.note_context_calls += 1

    def save_turn(self, messages, turn_id=None):
        self.saved_turns.append(list(messages))
        return {"pending": True, "results": [], "queued": True, "turn_id": turn_id}

    def add_turn(self, messages):
        self.saved_turns.append(list(messages))
        return {}


def _fake_ok_response(text="你好，我是 DeepSeek。"):
    fake_response = Mock()
    fake_response.json.return_value = {
        "choices": [{"message": {"content": text}}],
        "usage": {
            "prompt_tokens": 100,
            "completion_tokens": 50,
            "total_tokens": 150,
        },
    }
    fake_response.raise_for_status.return_value = None
    return fake_response


def _fake_success_run_question(prompt, budget_tracker=None, messages=None, **kwargs):
    """假的 run_question（和 test_web 同款）：直接返回一轮成功假回答。"""
    return {
        "mode": "real",
        "route": {
            "task_type": "question",
            "provider": "deepseek",
            "model": "deepseek-flash",
        },
        "result": {
            "text": "假回答",
            "model": "deepseek-flash",
            "cost_usd": 0.0001,
            "usage": {"total_tokens": 10},
        },
        "message": "真实调用完成。",
        "model_status": {},
    }


def _raising_caller(prompt):
    """假小模型：永远不可用（模拟没 Key / 断线），分类改写必须降级。"""
    raise RuntimeError("模型不可用（测试假件）")


# ---------- A5a：每轮只检索一次 ----------


def test_web_ask_searches_memory_only_once_per_turn(tmp_path, monkeypatch):
    """网页/渠道主链路一轮问答：search(reinforce=True) 只调一次、
    note_context 只调一次（以前 ask 和 run_question 各一次，共两次）。"""
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test-key")
    tracker = BudgetTracker(file_path=tmp_path / "budget_usage.json")
    store = CountingStore(
        memories=[
            {"id": "m0", "text": "用户叫 BOOS。", "score": 0.9,
             "source": "semantic", "metadata": {"confirmed": True}}
        ]
    )
    state = ChatState(budget_tracker=tracker, memory_store=store)
    with patch(
        "providers.deepseek.requests.post", return_value=_fake_ok_response()
    ):
        result = state.ask("你记得我叫什么吗？")
    assert result["mode"] == "real"
    reinforce_searches = [c for c in store.search_calls if c["reinforce"]]
    assert len(reinforce_searches) == 1
    assert len(store.search_calls) == 1
    assert store.note_context_calls == 1


def test_run_question_direct_call_searches_once(tmp_path, monkeypatch):
    """命令行/直接调 run_question（没人替它检索过）：它自己检索一次，
    守住 CLI 路径不回归。"""
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test-key")
    tracker = BudgetTracker(file_path=tmp_path / "budget_usage.json")
    store = CountingStore(
        memories=[
            {"id": "m0", "text": "用户叫 BOOS。", "score": 0.9,
             "source": "semantic", "metadata": {"confirmed": True}}
        ]
    )
    with patch(
        "providers.deepseek.requests.post", return_value=_fake_ok_response()
    ):
        outcome = run_question(
            "你记得我叫什么吗？", budget_tracker=tracker, memory_store=store
        )
    assert outcome["mode"] == "real"
    assert len(store.search_calls) == 1
    assert store.search_calls[0]["reinforce"] is True
    assert store.note_context_calls == 1


# ---------- A5b：相关性阈值门 ----------


def test_gate_drops_low_score_candidates():
    """低于阈值的候选被门挡住；高分和原样命中（verbatim=1.0）照常过；
    没给分数的条目不乱杀（判不了就不挡）。"""
    store = CountingStore(
        memories=[
            {"id": "hi", "text": "高分记忆", "score": 0.95},
            {"id": "edge", "text": "刚过线", "score": 0.4},
            {"id": "low", "text": "低分碎片", "score": 0.39},
            {"id": "verb", "text": "原样命中", "score": 1.0},
            {"id": "noscore", "text": "没分数的条目", "metadata": {}},
        ]
    )
    kept = retrieve_memory_context(store, "随便问问", turn_id="t1")
    assert [m["id"] for m in kept] == ["hi", "edge", "verb", "noscore"]


def test_gate_all_low_scores_abstains():
    """全部不过线：本轮不拼记忆块（abstain），不拿近似记忆猜答案。"""
    store = CountingStore(
        memories=[
            {"id": "a", "text": "碎片一", "score": 0.12},
            {"id": "b", "text": "碎片二", "score": 0.2},
        ]
    )
    kept = retrieve_memory_context(store, "帮我扩大范围", turn_id="t2")
    assert kept == []
    assert _memory_block(kept) == ""


def test_gate_low_score_memory_not_injected_into_prompt(tmp_path, monkeypatch):
    """端到端（web 路）：低分记忆不进发给模型的提示；高分对照组正常进。"""
    tracker = BudgetTracker(file_path=tmp_path / "budget_usage.json")
    seen = {}

    def _capturing_fake(prompt, budget_tracker=None, messages=None, **kwargs):
        seen["prompt"] = prompt
        seen["kwargs"] = kwargs
        return _fake_success_run_question(
            prompt, budget_tracker, messages, **kwargs
        )

    monkeypatch.setattr("web.server.run_question", _capturing_fake)

    low_store = CountingStore(
        memories=[{"id": "x", "text": "毫不相关的碎片记忆", "score": 0.1,
                   "metadata": {}}]
    )
    state = ChatState(budget_tracker=tracker, memory_store=low_store)
    result = state.ask("今天天气怎么样？")
    assert result["mode"] == "real"
    assert "毫不相关的碎片记忆" not in seen["prompt"]
    assert seen["prompt"] == "今天天气怎么样？"

    high_store = CountingStore(
        memories=[{"id": "y", "text": "用户住在广州。", "score": 0.92,
                   "metadata": {"confirmed": True}}]
    )
    state2 = ChatState(budget_tracker=tracker, memory_store=high_store)
    result = state2.ask("我住哪个城市？")
    assert result["mode"] == "real"
    assert "用户住在广州。" in seen["prompt"]


# ---------- A5c：样板句中性化 ----------


def test_memory_block_has_no_dingtou_sample_sentence():
    """记忆块模板里不再出现“定投/万家纳指”样板句（那是 BOOS 的具体
    事务，曾经把模型带偏过）。记忆本身是中性内容时，整块都不该有。"""
    block = _memory_block(
        [{"text": "用户喜欢喝茶", "metadata": {"confirmed": True, "source": "user"}}]
    )
    assert block
    assert "定投" not in block
    assert "万家纳指" not in block


# ---------- A4a：Standalone 改写 ----------

_INCIDENT_HISTORY = [
    {"role": "user", "content": "我想给自己扩大权限，先试第二条，只读探测一下工作区外的目录"},
    {"role": "assistant", "content": "第二条是只读探测工作区外目录，风险低，但要你确认了才能做。"},
]
_INCIDENT_STATE = {
    "last_task": "给自己扩大权限，试第二条：只读探测工作区外的目录",
    "params": {},
    "last_tool": None,
}
_REWRITTEN = "把只读探测工作区外目录的范围扩大"


def test_rewrite_followup_with_history_uses_model():
    """有历史时：短句被小模型改写成自包含句。"""
    seen = {}

    def caller(prompt):
        seen["prompt"] = prompt
        return _REWRITTEN

    out = fw.rewrite_followup(
        "帮我扩大范围", _INCIDENT_HISTORY, _INCIDENT_STATE, model_caller=caller
    )
    assert out == _REWRITTEN
    # 改写提示里带了上文（不然模型无从改写）。
    assert "只读探测" in seen["prompt"]


def test_rewrite_skips_without_history():
    """无历史：跳过改写、不调模型、原样返回。"""

    def caller(prompt):  # pragma: no cover - 被调到就是失败
        raise AssertionError("无历史时不该调模型")

    assert fw.rewrite_followup("帮我扩大范围", [], None, model_caller=caller) == "帮我扩大范围"
    assert fw.rewrite_followup("帮我扩大范围", None, None, model_caller=caller) == "帮我扩大范围"


def test_rewrite_degrades_when_model_unavailable():
    """模型不可用：静默降级用原句，不许把主链路搞挂。"""
    out = fw.rewrite_followup(
        "帮我扩大范围", _INCIDENT_HISTORY, _INCIDENT_STATE,
        model_caller=_raising_caller,
    )
    assert out == "帮我扩大范围"


@pytest.mark.parametrize(
    "garbage",
    [
        "",  # 空
        "好",  # 过短
        "今天天气晴朗，适合出门散步、购物、看电影、喝咖啡、逛公园，" * 8,  # 过长且无关
        "量子计算机是一种利用量子力学原理进行信息处理的新型计算设备",  # 和原句/上文完全无关
    ],
)
def test_rewrite_degrades_on_garbage_output(garbage):
    """改写结果过长/过短/与原句完全无关：弃用改写、用原句。"""
    out = fw.rewrite_followup(
        "帮我扩大范围", _INCIDENT_HISTORY, _INCIDENT_STATE,
        model_caller=lambda prompt: garbage,
    )
    assert out == "帮我扩大范围"


# ---------- A4b：分类 ----------


def test_classify_incident_sentence_is_followup_delta():
    """事故段子：上文在聊权限扩大/试第二条，“帮我扩大范围”必须判
    followup（delta），不许判 new_task——哪怕小模型不可用，规则也要兜住。"""
    kind = fw.classify_turn(
        "帮我扩大范围", _INCIDENT_HISTORY, _INCIDENT_STATE,
        model_caller=_raising_caller,
    )
    assert kind == "followup_delta"


def test_classify_no_history_is_new_task():
    """没有上文时，同样的短句只能是新任务（没有可接的上文）。"""
    kind = fw.classify_turn("帮我扩大范围", [], None, model_caller=_raising_caller)
    assert kind == "new_task"


def test_classify_complete_question_is_new_task():
    """带完整问题的新句子，哪怕有历史也是新任务。"""
    kind = fw.classify_turn(
        "广州明天的天气怎么样？", _INCIDENT_HISTORY, _INCIDENT_STATE,
        model_caller=_raising_caller,
    )
    assert kind == "new_task"


def test_classify_chitchat():
    """打招呼/道谢是闲聊，不是任务也不是追问。"""
    assert fw.classify_turn("你好", _INCIDENT_HISTORY, _INCIDENT_STATE,
                            model_caller=_raising_caller) == "chitchat"
    assert fw.classify_turn("谢谢", _INCIDENT_HISTORY, _INCIDENT_STATE,
                            model_caller=_raising_caller) == "chitchat"


@pytest.mark.parametrize(
    "text,expected",
    [
        ("继续", "followup_delta"),
        ("换成第二个方案", "followup_delta"),
        ("那个方案具体是什么来着", "followup_question"),
        ("上面那个是什么意思", "followup_question"),
    ],
)
def test_classify_signal_words(text, expected):
    """信号词规则：继续/换成 → 增量调整；那个/上面 + 问法 → 追问。"""
    kind = fw.classify_turn(
        text, _INCIDENT_HISTORY, _INCIDENT_STATE, model_caller=_raising_caller
    )
    assert kind == expected


# ---------- A4 端到端：事故回归（web 主链路） ----------


def test_incident_end_to_end_followup_rewrite_and_state(tmp_path, monkeypatch):
    """模拟事故全程：第一轮聊权限扩大/试第二条，第二轮只说“帮我扩大
    范围”——分类必须是 followup、检索和路由用改写句、发给模型的提示
    带上一任务信息、历史里存的仍是原句。"""
    tracker = BudgetTracker(file_path=tmp_path / "budget_usage.json")
    store = CountingStore(memories=[])
    seen = {}

    def _capturing_fake(prompt, budget_tracker=None, messages=None, **kwargs):
        seen["prompt"] = prompt
        seen["kwargs"] = kwargs
        return _fake_success_run_question(
            prompt, budget_tracker, messages, **kwargs
        )

    monkeypatch.setattr("web.server.run_question", _capturing_fake)
    state = ChatState(
        budget_tracker=tracker,
        memory_store=store,
        followup_caller=lambda prompt: _REWRITTEN,
    )
    first = state.ask("我想给自己扩大权限，先试第二条，只读探测一下工作区外的目录")
    assert first["mode"] == "real"
    # 第一轮是新任务：任务状态记下了它。
    task_state = state.task_state()
    assert task_state and "只读探测" in (task_state.get("last_task") or "")

    second = state.ask("帮我扩大范围")
    assert second["mode"] == "real"
    # 分类痕迹：这一轮被判成 followup_delta（不是 new_task）。
    assert state.last_turn_kind() == "followup_delta"
    # 检索用的是改写句，不是原短句。
    assert store.search_calls[-1]["query"] == _REWRITTEN
    # 路由用改写句（route_text 传给 run_question）。
    assert seen["kwargs"].get("route_text") == _REWRITTEN
    # 原话仍以 original_prompt 传下去（存记忆/任务目标用原话）。
    assert seen["kwargs"].get("original_prompt") == "帮我扩大范围"
    # 发给模型的提示带上一任务信息（改写句 + 上一任务状态块都算数）。
    assert "只读探测" in seen["prompt"]
    # 历史里存的是原句，不是改写句。
    user_texts = [m["content"] for m in state.messages if m["role"] == "user"]
    assert user_texts[-1] == "帮我扩大范围"
    assert _REWRITTEN not in user_texts


def test_ask_survives_followup_model_failure(tmp_path, monkeypatch):
    """改写/分类的小模型挂了：整轮照常回答，用原句检索，不许崩。"""
    tracker = BudgetTracker(file_path=tmp_path / "budget_usage.json")
    store = CountingStore(memories=[])
    seen = {}

    def _capturing_fake(prompt, budget_tracker=None, messages=None, **kwargs):
        seen["prompt"] = prompt
        seen["kwargs"] = kwargs
        return _fake_success_run_question(
            prompt, budget_tracker, messages, **kwargs
        )

    monkeypatch.setattr("web.server.run_question", _capturing_fake)
    state = ChatState(
        budget_tracker=tracker,
        memory_store=store,
        followup_caller=_raising_caller,
    )
    assert state.ask("我想给自己扩大权限，先试第二条，只读探测一下工作区外的目录")["mode"] == "real"
    result = state.ask("帮我扩大范围")
    assert result["mode"] == "real"
    assert result["reply"] == "假回答"
    # 降级：检索用原句。
    assert store.search_calls[-1]["query"] == "帮我扩大范围"


# ---------- Provider：temperature 透传（改写要 temperature=0） ----------


def test_deepseek_provider_passes_temperature_when_set(tmp_path, monkeypatch):
    """chat_messages 传 temperature 时进请求体；不传时请求体里没有
    这个键（老行为一个字不变）。"""
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test-key")
    from providers.deepseek import DeepSeekProvider

    tracker = BudgetTracker(file_path=tmp_path / "budget_usage.json")
    provider = DeepSeekProvider(api_key="sk-test-key", budget_tracker=tracker)
    captured = {}

    def _post(url, headers=None, json=None, timeout=None):
        captured.update(json or {})
        return _fake_ok_response()

    with patch("providers.deepseek.requests.post", side_effect=_post):
        provider.chat_messages(
            [{"role": "user", "content": "hi"}], temperature=0
        )
    assert captured.get("temperature") == 0

    captured.clear()
    with patch("providers.deepseek.requests.post", side_effect=_post):
        provider.chat_messages([{"role": "user", "content": "hi"}])
    assert "temperature" not in captured
