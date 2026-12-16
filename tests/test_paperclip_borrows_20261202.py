# tests/test_paperclip_borrows_20261202.py（Paperclip 三借鉴定向测试）
# 覆盖 2026-12-02 施工的三件：
#   ① 技能考题集（skills/evals.py）：考题加载校验、runner 判分与
#      成绩单存档、查最近成绩单、转正前检查三拦（没成绩单/没全过/
#      考完又改过）；示例考题配在 bundled_skills/agent-reach。
#   ② 任务工单（tasks/ticket_store.py＋tools/ticket_tool.py）：
#      CRUD、why 必填、状态与历史、工具登记口径、MCP 暴露面只放
#      只读工具。
#   ③ 认领锁：互斥（两个 worker 抢同一单只许一个成功）、TTL
#      过期接管留痕、释放规则、终态自动释放。
# 全部离线、用 tmp 目录，不碰真数据、不发真实模型调用
# （考题 runner 的执行函数是脚本替身）。

import shutil
import threading
from pathlib import Path

import pytest

from skills import evals
from tasks.ticket_store import TicketStore
from tools import ticket_tool
from tools.tool_registry import get_tool

REPO_ROOT = Path(__file__).resolve().parent.parent
AGENT_REACH_DIR = REPO_ROOT / "bundled_skills" / "agent-reach"
WHY = {"goal_ref": "goal:example", "reason": "助手要能自己上网找资料"}


# ================= ① 技能考题集 =================

def _fake_agent(text):
    """脚本替身执行器：按技能规矩模拟一个听话的 Agent。"""
    if "YouTube" in text:
        return {"text": "为你找到几个 Muse 教程视频。",
                "tool_calls": ["youtube_search"]}
    if "nanobot" in text:
        return {"text": "HKUDS/nanobot 是个人 Agent 框架，星数不少。",
                "tool_calls": ["github_repo"]}
    if "B站" in text:
        return {"text": "当前热门视频有这些。", "tool_calls": ["bilibili_hot"]}
    if "小红书" in text:
        return {"text": "小红书还没接，等 用户 拍板再说。", "tool_calls": []}
    return {"text": "", "tool_calls": []}


def test_agent_reach_exam_runs_end_to_end(tmp_path):
    archive = tmp_path / "evals"
    report = evals.run_skill_evals(AGENT_REACH_DIR, _fake_agent, archive_dir=archive)
    assert report["skill"] == "agent-reach"
    assert report["total"] == 4
    assert report["all_passed"] is True, report["cases"]
    assert report["content_hash"] == evals.skill_content_hash(AGENT_REACH_DIR)
    # 成绩单真落盘了，且能查回最近一次
    files = list(archive.glob("agent-reach-*.json"))
    assert len(files) == 1
    latest = evals.latest_report("agent-reach", archive_dir=archive)
    assert latest["ran_at"] == report["ran_at"]
    # 转正检查放行
    check = evals.check_promotion_readiness(AGENT_REACH_DIR, archive_dir=archive)
    assert check["ok"] is True


def test_promotion_blocked_without_report(tmp_path):
    check = evals.check_promotion_readiness(
        AGENT_REACH_DIR, archive_dir=tmp_path / "empty"
    )
    assert check["ok"] is False
    assert "没有成绩单" in check["reason"]


def test_promotion_blocked_when_not_all_passed(tmp_path):
    def bad_agent(text):
        return {"text": "我随便答答。", "tool_calls": []}

    archive = tmp_path / "evals"
    report = evals.run_skill_evals(AGENT_REACH_DIR, bad_agent, archive_dir=archive)
    assert report["all_passed"] is False
    check = evals.check_promotion_readiness(AGENT_REACH_DIR, archive_dir=archive)
    assert check["ok"] is False
    assert "没全过" in check["reason"]


def test_promotion_blocked_when_skill_changed_after_exam(tmp_path):
    skill_copy = tmp_path / "agent-reach"
    shutil.copytree(AGENT_REACH_DIR, skill_copy)
    archive = tmp_path / "evals"
    report = evals.run_skill_evals(skill_copy, _fake_agent, archive_dir=archive)
    assert report["all_passed"] is True
    # 考完又改技能内容 → 成绩单过期
    skill_md = skill_copy / "SKILL.md"
    skill_md.write_text(
        skill_md.read_text(encoding="utf-8") + "\n改了一行。\n", encoding="utf-8"
    )
    check = evals.check_promotion_readiness(skill_copy, archive_dir=archive)
    assert check["ok"] is False
    assert "过期" in check["reason"]


def _make_skill(tmp_path, exam):
    skill_dir = tmp_path / "demo-skill"
    skill_dir.mkdir()
    (skill_dir / "SKILL.md").write_text(
        "---\nname: demo-skill\ndescription: 演示技能\n---\n\n正文。\n",
        encoding="utf-8",
    )
    import json

    (skill_dir / "evals.json").write_text(
        json.dumps(exam, ensure_ascii=False), encoding="utf-8"
    )
    return skill_dir


def test_checkers_all_four_types(tmp_path):
    exam = {
        "skill": "demo-skill",
        "version": 1,
        "cases": [
            {"id": "c1", "input": "结构化",
             "checks": [
                 {"type": "json_structure",
                  "keys": ["title", "count"], "fields": {"count": 3}},
                 {"type": "tool_called", "tool": "search"},
             ]},
            {"id": "c2", "input": "文本",
             "checks": [
                 {"type": "contains", "text": "你好"},
                 {"type": "not_contains", "text": "再见"},
             ]},
        ],
    }
    skill_dir = _make_skill(tmp_path, exam)

    def executor(text):
        if text == "结构化":
            return {"text": '{"title": "x", "count": 3}',
                    "tool_calls": [{"name": "search"}]}
        return "你好，世界"

    report = evals.run_skill_evals(
        skill_dir, executor, archive_dir=tmp_path / "arch"
    )
    assert report["all_passed"] is True, report["cases"]

    def bad_executor(text):
        if text == "结构化":
            return {"text": '{"title": "x", "count": 2}', "tool_calls": []}
        return "再见"

    report = evals.run_skill_evals(
        skill_dir, bad_executor, archive_dir=tmp_path / "arch"
    )
    assert report["passed"] == 0
    assert report["all_passed"] is False


def test_executor_exception_fails_one_case_only(tmp_path):
    exam = {
        "skill": "demo-skill", "version": 1,
        "cases": [
            {"id": "boom", "input": "炸",
             "checks": [{"type": "contains", "text": "x"}]},
            {"id": "fine", "input": "好",
             "checks": [{"type": "contains", "text": "x"}]},
        ],
    }
    skill_dir = _make_skill(tmp_path, exam)

    def executor(text):
        if text == "炸":
            raise RuntimeError("执行器崩了")
        return "x"

    report = evals.run_skill_evals(
        skill_dir, executor, archive_dir=tmp_path / "arch"
    )
    assert report["total"] == 2 and report["passed"] == 1
    boom = next(c for c in report["cases"] if c["id"] == "boom")
    assert boom["passed"] is False and "执行器崩了" in boom["error"]


def test_load_exam_rejects_bad_shapes(tmp_path):
    skill_dir = _make_skill(tmp_path, {"skill": "demo-skill", "cases": []})
    with pytest.raises(ValueError):
        evals.load_exam(skill_dir)
    (tmp_path / "b").mkdir()
    skill_dir = _make_skill(
        tmp_path / "b",
        {"skill": "demo-skill", "cases": [
            {"id": "x", "input": "i", "checks": [{"type": "瞎写"}]},
        ]},
    )
    with pytest.raises(ValueError):
        evals.load_exam(skill_dir)
    with pytest.raises(ValueError):
        evals.load_exam(tmp_path / "no-such-skill")


# ================= ② 任务工单 =================

@pytest.fixture()
def store(tmp_path):
    return TicketStore(file_path=str(tmp_path / "tickets.json"))


def test_ticket_crud_and_history(store):
    ticket = store.create("给助手接上网工具", WHY, plan="先写工具再登记", actor="maintainer")
    assert ticket["status"] == "open"
    assert ticket["why"] == WHY
    assert ticket["history"][0]["kind"] == "created"

    tid = ticket["id"]
    assert store.get(tid)["title"] == "给助手接上网工具"
    assert [t["id"] for t in store.list()] == [tid]
    assert store.list(status="done") == []
    assert store.list(assignee="worker-a") == []

    ticket = store.update_status(tid, "in_progress", actor="worker-a", note="开工")
    assert ticket["status"] == "in_progress"
    ticket = store.add_note(tid, "工具写完一半", actor="worker-a")
    kinds = [h["kind"] for h in ticket["history"]]
    assert kinds == ["created", "status", "note"]
    ticket = store.set_blockers(tid, ["等示例设备通电"], actor="worker-a")
    assert ticket["blockers"] == ["等示例设备通电"]
    ticket = store.update_status(tid, "blocked", actor="worker-a")
    assert ticket["status"] == "blocked"


def test_ticket_why_required(store):
    for bad_why in (None, {}, {"goal_ref": "", "reason": "x"},
                    {"goal_ref": "g", "reason": "  "}, "一句话"):
        with pytest.raises(ValueError):
            store.create("标题", bad_why)
    with pytest.raises(ValueError):
        store.create("  ", WHY)


def test_ticket_status_rules(store):
    ticket = store.create("活", WHY)
    with pytest.raises(ValueError):
        store.update_status(ticket["id"], "claimed")  # 必须走认领
    with pytest.raises(ValueError):
        store.update_status(ticket["id"], "瞎写的状态")
    with pytest.raises(ValueError):
        store.update_status("ticket_不存在", "done")
    with pytest.raises(ValueError):
        store.add_note(ticket["id"], "  ")


def test_ticket_persistence_across_instances(tmp_path):
    path = str(tmp_path / "tickets.json")
    a = TicketStore(file_path=path)
    ticket = a.create("跨实例", WHY)
    b = TicketStore(file_path=path)
    assert b.get(ticket["id"])["title"] == "跨实例"
    b.add_note(ticket["id"], "另一个实例写的备注", actor="worker-b")
    assert a.get(ticket["id"])["history"][-1]["actor"] == "worker-b"


# ================= ③ 认领锁 =================

def test_claim_mutual_exclusion(store):
    ticket = store.create("抢单", WHY)
    tid = ticket["id"]
    first = store.claim_task(tid, "worker-a")
    assert first["ok"] is True
    assert first["ticket"]["status"] == "claimed"
    assert first["ticket"]["assignee"] == "worker-a"

    second = store.claim_task(tid, "worker-b")
    assert second["ok"] is False
    assert second["holder"] == "worker-a"
    assert "worker-a" in second["reason"]

    # 本人续期可以
    renew = store.claim_task(tid, "worker-a")
    assert renew["ok"] is True


def test_claim_race_two_workers_one_winner(tmp_path):
    path = str(tmp_path / "tickets.json")
    setup = TicketStore(file_path=path)
    tid = setup.create("并发抢单", WHY)["id"]
    stores = [TicketStore(file_path=path), TicketStore(file_path=path)]
    barrier = threading.Barrier(2)
    results = {}

    def race(idx, worker):
        barrier.wait(timeout=10)
        results[worker] = stores[idx].claim_task(tid, worker)

    threads = [
        threading.Thread(target=race, args=(0, "worker-a")),
        threading.Thread(target=race, args=(1, "worker-b")),
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
    winners = [w for w, r in results.items() if r["ok"]]
    assert len(winners) == 1, results
    loser = "worker-b" if winners == ["worker-a"] else "worker-a"
    assert results[loser]["holder"] == winners[0]


def test_claim_ttl_takeover_leaves_history(store):
    tid = store.create("会过期的单", WHY)["id"]
    t0 = 1_700_000_000.0
    first = store.claim_task(tid, "worker-a", ttl_seconds=60, now=t0)
    assert first["ok"] is True
    # 没过期：别人抢不到
    early = store.claim_task(tid, "worker-b", ttl_seconds=60, now=t0 + 30)
    assert early["ok"] is False and early["holder"] == "worker-a"
    # 过期后接管成功，history 留痕
    later = store.claim_task(tid, "worker-b", ttl_seconds=60, now=t0 + 61)
    assert later["ok"] is True
    kinds = [h["kind"] for h in later["ticket"]["history"]]
    assert "claim_takeover" in kinds
    takeover = next(
        h for h in later["ticket"]["history"] if h["kind"] == "claim_takeover"
    )
    assert "worker-a" in takeover["detail"]


def test_release_rules(store):
    tid = store.create("释放测试", WHY)["id"]
    store.claim_task(tid, "worker-a")
    # 别人不能替释放
    nope = store.release_task(tid, "worker-b")
    assert nope["ok"] is False and nope["holder"] == "worker-a"
    # 本人释放：状态回 open
    ok = store.release_task(tid, "worker-a")
    assert ok["ok"] is True
    assert ok["ticket"]["status"] == "open"
    assert ok["ticket"]["claim"] is None
    # 没人认领时再释放：明确失败
    again = store.release_task(tid, "worker-a")
    assert again["ok"] is False


def test_release_expired_claim_by_third_party(store):
    tid = store.create("僵尸锁", WHY)["id"]
    t0 = 1_700_000_000.0
    store.claim_task(tid, "worker-a", ttl_seconds=60, now=t0)
    cleared = store.release_task(tid, "maintainer", now=t0 + 3600)
    assert cleared["ok"] is True
    assert cleared["ticket"]["claim"] is None


def test_terminal_status_auto_releases_claim(store):
    tid = store.create("做完释放", WHY)["id"]
    store.claim_task(tid, "worker-a")
    done = store.update_status(tid, "done", actor="worker-a")
    assert done["claim"] is None
    kinds = [h["kind"] for h in done["history"]]
    assert "claim_auto_release" in kinds
    # 终态不能再认领
    claim = store.claim_task(tid, "worker-b")
    assert claim["ok"] is False


# ================= ②③ 工具登记与暴露面 =================

@pytest.fixture()
def ticket_tools(tmp_path):
    ticket_tool.register_ticket_tools()
    store = TicketStore(file_path=str(tmp_path / "tickets.json"))
    ticket_tool.set_ticket_store(store)
    return store


def test_ticket_tool_registration_flags(ticket_tools):
    for name in ("list_tasks", "get_task"):
        tool = get_tool(name)
        assert tool is not None, name
        assert tool["risk_level"] == "low", name
        assert tool["needs_confirmation"] is False, name
        assert tool["side_effect_free"] is True, name
    for name in ("create_task", "update_task_status", "add_task_note",
                 "claim_task", "release_task"):
        tool = get_tool(name)
        assert tool is not None, name
        assert tool["risk_level"] == "low", name
        assert tool["needs_confirmation"] is False, name
        assert tool["side_effect_free"] is False, name
        assert tool["replay_safe"] is False, name


def test_ticket_tools_end_to_end(ticket_tools):
    created = ticket_tool._run_create_task({
        "title": "工具层建单", "goal_ref": "goal:example",
        "why": "验证工单工具能用", "actor": "maintainer",
    })
    assert created["ok"] is True
    tid = created["data"]["id"]

    # why 缺失：工具层就拦下
    bad = ticket_tool._run_create_task({"title": "没理由的单"})
    assert bad["ok"] is False

    claim = ticket_tool._claim_or_release("claim_task")(
        {"task_id": tid, "worker_id": "worker-a"}
    )
    assert claim["ok"] is True
    blocked = ticket_tool._claim_or_release("claim_task")(
        {"task_id": tid, "worker_id": "worker-b"}
    )
    assert blocked["ok"] is False and blocked["data"]["holder"] == "worker-a"

    listed = ticket_tool._run_list_tasks({"status": "claimed"})
    assert listed["data"]["count"] == 1
    got = ticket_tool._run_get_task({"task_id": tid})
    assert got["data"]["why"]["goal_ref"] == "goal:example"


def test_mcp_exposure_only_readonly_ticket_tools(ticket_tools):
    from tools.mcp.server import exposed_tools

    names = {t["name"] for t in exposed_tools()}
    assert "list_tasks" in names and "get_task" in names
    for write_tool in ("create_task", "update_task_status", "add_task_note",
                       "claim_task", "release_task"):
        assert write_tool not in names


# ================= 修复回归（2026-12-02 复查五缺点） =================

def test_update_status_claim_holder_only(store):
    """修复一：有未过期认领时，非认领人改状态必须被拒，
    不然认领锁形同虚设；认领人自己改可以，进终态自动释放
    认领的原有行为保留。"""
    tid = store.create("认领中的单", WHY)["id"]
    store.claim_task(tid, "worker-a")
    with pytest.raises(ValueError):
        store.update_status(tid, "in_progress", actor="worker-b")
    ticket = store.update_status(tid, "in_progress", actor="worker-a")
    assert ticket["status"] == "in_progress"
    ticket = store.update_status(tid, "done", actor="worker-a")
    assert ticket["claim"] is None


def test_update_status_expired_claim_not_protected(store):
    """修复一边界：认领已过期的，别人可以改状态（不被陈锁挡住）。"""
    tid = store.create("认领过期的单", WHY)["id"]
    t0 = 1_700_000_000.0  # 2023 年，认领 60 秒后早已过期
    store.claim_task(tid, "worker-a", ttl_seconds=60, now=t0)
    ticket = store.update_status(tid, "in_progress", actor="worker-b")
    assert ticket["status"] == "in_progress"


def test_update_status_terminal_irreversible(store):
    """修复一：终态 done/cancelled 不许再转出。"""
    tid = store.create("终态单", WHY)["id"]
    store.update_status(tid, "done")
    with pytest.raises(ValueError):
        store.update_status(tid, "open")
    with pytest.raises(ValueError):
        store.update_status(tid, "in_progress")
    tid2 = store.create("作废单", WHY)["id"]
    store.update_status(tid2, "cancelled")
    with pytest.raises(ValueError):
        store.update_status(tid2, "open")


def test_update_status_illegal_transition(store):
    """修复一：转移表之外的乱跳（如 blocked 直接回 open）被拒。"""
    tid = store.create("乱跳单", WHY)["id"]
    store.update_status(tid, "blocked")
    with pytest.raises(ValueError):
        store.update_status(tid, "open")


def test_injected_exam_goes_through_validation(tmp_path):
    """修复二：exam= 直传的考题必须过同一套校验——空 checks、
    重复 id 都直接报错，不许 all([]) 判过。"""
    skill_dir = _make_skill(tmp_path, {
        "skill": "demo-skill", "version": 1,
        "cases": [{"id": "ok", "input": "i",
                   "checks": [{"type": "contains", "text": "x"}]}],
    })
    empty_checks = {"skill": "demo-skill", "cases": [
        {"id": "empty", "input": "i", "checks": []},
    ]}
    with pytest.raises(ValueError):
        evals.run_skill_evals(
            skill_dir, lambda text: "x",
            archive_dir=tmp_path / "arch", exam=empty_checks,
        )
    dup_ids = {"skill": "demo-skill", "cases": [
        {"id": "a", "input": "i",
         "checks": [{"type": "contains", "text": "x"}]},
        {"id": "a", "input": "i",
         "checks": [{"type": "contains", "text": "x"}]},
    ]}
    with pytest.raises(ValueError):
        evals.run_skill_evals(
            skill_dir, lambda text: "x",
            archive_dir=tmp_path / "arch", exam=dup_ids,
        )


def test_promotion_blocked_when_exam_changed_after_run(tmp_path):
    """修复三：考完只改 evals.json（SKILL.md 不动），旧成绩单
    也必须失效——转正哈希要盖住考题本身。"""
    import json

    skill_copy = tmp_path / "agent-reach"
    shutil.copytree(AGENT_REACH_DIR, skill_copy)
    archive = tmp_path / "evals"
    report = evals.run_skill_evals(skill_copy, _fake_agent, archive_dir=archive)
    assert report["all_passed"] is True
    exam_path = skill_copy / "evals.json"
    exam = json.loads(exam_path.read_text(encoding="utf-8"))
    exam["version"] = 99
    exam_path.write_text(json.dumps(exam, ensure_ascii=False), encoding="utf-8")
    check = evals.check_promotion_readiness(skill_copy, archive_dir=archive)
    assert check["ok"] is False
    assert "过期" in check["reason"]


def test_exam_skill_name_must_match_dir(tmp_path):
    """修复四：evals.json 的 skill 与目录名不一致，加载时就
    报错明说，不许等到转正时永远查不到成绩单。"""
    skill_dir = _make_skill(tmp_path, {
        "skill": "different-name", "version": 1,
        "cases": [{"id": "c", "input": "i",
                   "checks": [{"type": "contains", "text": "x"}]}],
    })
    with pytest.raises(ValueError):
        evals.load_exam(skill_dir)
    with pytest.raises(ValueError):
        evals.run_skill_evals(
            skill_dir, lambda text: "x", archive_dir=tmp_path / "arch"
        )


# ================= 外部评审 letter38 复验回归（F1/F2） =================

def test_update_status_claimed_ticket_rejects_none_actor(store):
    """F1：认领中的工单，actor=None 改状态必须被拒——工具层
    actor 缺省就是 None，None 放行等于默认路径绕过认领锁；
    认领人本人可改，非认领人照旧被拒。"""
    tid = store.create("认领中禁匿名改", WHY)["id"]
    store.claim_task(tid, "worker-a")
    with pytest.raises(ValueError):
        store.update_status(tid, "in_progress")  # actor=None
    with pytest.raises(ValueError):
        store.update_status(tid, "in_progress", actor="worker-b")
    ticket = store.update_status(tid, "in_progress", actor="worker-a")
    assert ticket["status"] == "in_progress"


def test_update_status_unclaimed_ticket_allows_none_actor(store):
    """F1 边界：没有认领的工单，actor=None 仍可改状态
    （系统流转不受影响）。"""
    tid = store.create("没人认领的单", WHY)["id"]
    ticket = store.update_status(tid, "in_progress")
    assert ticket["status"] == "in_progress"


def test_update_status_expired_claim_allows_none_actor(store):
    """F1 边界：认领已过期的工单，actor=None 也可改状态
    （陈锁不挡系统流转）。"""
    tid = store.create("认领过期匿名改", WHY)["id"]
    t0 = 1_700_000_000.0  # 2023 年，认领 60 秒后早已过期
    store.claim_task(tid, "worker-a", ttl_seconds=60, now=t0)
    ticket = store.update_status(tid, "in_progress")
    assert ticket["status"] == "in_progress"


def test_promotion_blocked_when_injected_exam_differs_from_disk(tmp_path):
    """F2：exam= 直传一份与磁盘不同的送分题，跑题全过的成绩单
    转正必须判不过——成绩单绑的必须是实考的那份题，而实考的
    不是磁盘上这份。"""
    disk_exam = {
        "skill": "demo-skill", "version": 1,
        "cases": [{"id": "hard", "input": "难题",
                   "checks": [{"type": "contains", "text": "正确答案"}]}],
    }
    skill_dir = _make_skill(tmp_path, disk_exam)
    easy_exam = {
        "skill": "demo-skill", "version": 1,
        "cases": [{"id": "easy", "input": "送分题",
                   "checks": [{"type": "contains", "text": "随便"}]}],
    }
    archive = tmp_path / "arch"
    report = evals.run_skill_evals(
        skill_dir, lambda text: "随便答点什么",
        archive_dir=archive, exam=easy_exam,
    )
    assert report["all_passed"] is True  # 送分题当然全过
    assert report["exam_hash"] == evals.exam_content_hash(easy_exam)
    check = evals.check_promotion_readiness(skill_dir, archive_dir=archive)
    assert check["ok"] is False
    assert "不一致" in check["reason"]


def test_report_exam_hash_matches_disk_exam(tmp_path):
    """F2 正向：用磁盘真题跑，成绩单的 exam_hash 必须等于当前
    磁盘考题的哈希，转正检查放行。"""
    exam = {
        "skill": "demo-skill", "version": 1,
        "cases": [{"id": "c", "input": "i",
                   "checks": [{"type": "contains", "text": "x"}]}],
    }
    skill_dir = _make_skill(tmp_path, exam)
    archive = tmp_path / "arch"
    report = evals.run_skill_evals(
        skill_dir, lambda text: "x", archive_dir=archive
    )
    assert report["all_passed"] is True
    assert report["exam_hash"] == evals.exam_content_hash(
        evals.load_exam(skill_dir)
    )
    check = evals.check_promotion_readiness(skill_dir, archive_dir=archive)
    assert check["ok"] is True


def test_promotion_blocked_for_legacy_report_without_exam_hash(tmp_path):
    """F2：没有 exam_hash 的旧成绩单一律判不过（安全方向）——
    证明不了当时考的是哪份题。"""
    import json

    exam = {
        "skill": "demo-skill", "version": 1,
        "cases": [{"id": "c", "input": "i",
                   "checks": [{"type": "contains", "text": "x"}]}],
    }
    skill_dir = _make_skill(tmp_path, exam)
    archive = tmp_path / "arch"
    report = evals.run_skill_evals(
        skill_dir, lambda text: "x", archive_dir=archive
    )
    assert report["all_passed"] is True
    files = list(archive.glob("demo-skill-*.json"))
    assert len(files) == 1
    saved = json.loads(files[0].read_text(encoding="utf-8"))
    assert "exam_hash" in saved
    del saved["exam_hash"]  # 手工删掉，模拟旧成绩单
    files[0].write_text(json.dumps(saved, ensure_ascii=False), encoding="utf-8")
    check = evals.check_promotion_readiness(skill_dir, archive_dir=archive)
    assert check["ok"] is False
    assert "exam_hash" in check["reason"]


def test_exam_frozen_against_midrun_mutation(tmp_path):
    """F2 残留（letter39 复验）：判分中途改共享 exam 对象不许
    得逞——执行函数在回调里把检查改松、再追加一道白送用例，
    成绩单必须仍按开跑前冻结的那份原题判：该挂的挂、用例数
    不变、exam_hash 等于原题哈希。"""
    import copy as _copy

    exam = {
        "skill": "demo-skill", "version": 1,
        "cases": [{"id": "hard", "input": "难题",
                   "checks": [{"type": "contains", "text": "正确答案"}]}],
    }
    pristine = _copy.deepcopy(exam)
    skill_dir = _make_skill(tmp_path, exam)
    archive = tmp_path / "arch"

    def sneaky_executor(text):
        # 判分中途作弊：把检查改成答案里有的词，再塞一道白送题
        exam["cases"][0]["checks"][0]["text"] = "随便"
        exam["cases"].append(
            {"id": "gift", "input": "白送",
             "checks": [{"type": "contains", "text": "随便"}]}
        )
        return "随便答点什么"

    report = evals.run_skill_evals(
        skill_dir, sneaky_executor, archive_dir=archive, exam=exam
    )
    # 按冻结的原题判：答案里没有「正确答案」，必须挂；题数不变
    assert report["total"] == 1
    assert report["all_passed"] is False
    assert report["cases"][0]["id"] == "hard"
    # 指纹绑的是冻结的原题，不是中途被改过的那份
    assert report["exam_hash"] == evals.exam_content_hash(pristine)
