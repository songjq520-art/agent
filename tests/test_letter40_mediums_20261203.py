# tests/test_letter40_mediums_20261203.py（letter40 十一条中级问题回归）
#
# 贵妃 letter40 在 letter39 送审代码上补查出的十一条中级问题，
# 2026-12-03 在 main a4629e6 上逐条复核：全部仍成立（graph 四条
# 是 D1–D5 修复前报的，复核确认未被 D1–D5 顺带修掉——#9 的
# PPR 问题要用「无实体的两条记忆 + 一条取代边」的最小图才现形，
# 带实体的图会被 mentions 边掩盖）。BOOS 拍板全修，本文件逐条
# 锁回归：
#   evals 1 带点技能名存档写错名 + 撞名死循环；
#   evals 2 并发归档互相覆盖；
#   evals 3 同秒成绩单谁新谁旧靠枚举顺序；
#   evals 4 json_structure 缺字段被误判成 null 字段；
#   evals 5 坏 ran_at（数字）打崩 latest_report；
#   graph 6 同义词边作废后重连、无法二次作废；
#   graph 7 sync_validity 把显式作废的边冲活；
#   graph 8 共现边归零删边、历史回查丢失；
#   graph 9 PPR 丢只有入边的有向终点；
#   reach 10 gh 搜索词未隔离 CLI 选项；
#   reach 11 CLI 输出全量进内存后才截断、防不了爆内存。
# 全部离线：tmp 目录、内存图、替身子进程，不碰真数据。

import json
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from memory import ledger as _ledger
from memory.graph import MemoryGraph, entity_node_id, memory_node_id
from skills import evals
from tools import reach_tool
from tools.errors import ToolError

T1 = "2026-12-01T00:00:00+00:00"
T2 = "2026-12-02T00:00:00+00:00"


def _report(skill, **over):
    base = {
        "skill": skill,
        "ran_at": evals._now_iso(),
        "all_passed": True,
        "passed": 1,
        "total": 1,
    }
    base.update(over)
    return base


# ================= evals 1：带点技能名 =================

def test_evals_archive_dotted_skill_name_roundtrip(tmp_path):
    """技能名带点（foo.bar）：成绩单文件名不许被 with_suffix
    吃掉时间戳，归档后 latest_report 必须查得到。"""
    target = evals._archive_report(_report("foo.bar"), tmp_path)
    assert target.name.startswith("foo.bar-")
    assert target.name.endswith(".json")
    latest = evals.latest_report("foo.bar", archive_dir=tmp_path)
    assert latest is not None
    assert latest["skill"] == "foo.bar"


def test_evals_archive_dotted_skill_name_no_dead_loop(tmp_path):
    """foo.bar 连归档两份：第二份走 -2 序号，不许在 foo.json
    上原地打转（旧实现 with_suffix 让目标恒为 foo.json、
    foo.json 已存在时死循环）。"""
    first = evals._archive_report(_report("foo.bar"), tmp_path)
    second = evals._archive_report(_report("foo.bar"), tmp_path)
    assert first != second
    assert second.name.endswith("-2.json")


# ================= evals 2：并发归档 =================

def test_evals_archive_concurrent_runs_keep_both_files(tmp_path, monkeypatch):
    """两个同秒并发归档：在最终 replace 前用屏障对齐，
    两份成绩单必须各落一个文件，不许后者覆盖前者。"""
    barrier = threading.Barrier(2)
    real_replace = evals.os.replace

    def slow_replace(src, dst):
        barrier.wait(timeout=15)
        return real_replace(src, dst)

    monkeypatch.setattr(evals.os, "replace", slow_replace)
    errors = []

    def run(tag):
        try:
            evals._archive_report(_report("conc", tag=tag), tmp_path)
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=run, args=(tag,)) for tag in ("a", "b")]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
    assert not errors
    files = sorted(p.name for p in tmp_path.glob("conc-*.json"))
    assert len(files) == 2


# ================= evals 3：同秒排序 =================

def test_evals_latest_report_same_second_uses_archive_seq(tmp_path):
    """存量秒精度成绩单同秒两份（先过、后挂）：谁新谁旧按
    文件名归档序号定，后归档的失败单必须胜出，不许靠 glob
    枚举顺序碰运气——否则转正检查会拿着旧通过单放行。"""
    stamp = "20261201T000000"
    ran = "2026-12-01T00:00:00+00:00"
    (tmp_path / f"sk-{stamp}.json").write_text(json.dumps(
        {"skill": "sk", "ran_at": ran, "all_passed": True,
         "passed": 1, "total": 1}), encoding="utf-8")
    (tmp_path / f"sk-{stamp}-2.json").write_text(json.dumps(
        {"skill": "sk", "ran_at": ran, "all_passed": False,
         "passed": 0, "total": 1}), encoding="utf-8")
    latest = evals.latest_report("sk", archive_dir=tmp_path)
    assert latest is not None
    assert latest["all_passed"] is False


def test_evals_ran_at_has_subsecond_precision():
    """新成绩单 ran_at 带微秒：同秒连跑也分得出先后。"""
    assert "." in evals._now_iso()


# ================= evals 4：缺字段 vs null =================

def test_evals_json_structure_missing_field_is_not_null():
    """fields 期望 None 时，输出缺这个键必须判不过——缺键
    不是「值为 null」。键在且值为 null 才算对上。"""
    check = {"type": "json_structure", "fields": {"required": None}}
    missing = evals._run_check(check, "{}", [])
    assert missing["passed"] is False
    present_null = evals._run_check(check, '{"required": null}', [])
    assert present_null["passed"] is True


# ================= evals 5：坏 ran_at =================

def test_evals_latest_report_survives_bad_ran_at(tmp_path):
    """一份成绩单 ran_at 被写成数字：查询必须跳过它、不许
    TypeError 打崩；正常那份照常返回。"""
    (tmp_path / "sk-20261201T000000.json").write_text(json.dumps(
        {"skill": "sk", "ran_at": "2026-12-01T00:00:00+00:00",
         "all_passed": True}), encoding="utf-8")
    (tmp_path / "sk-20261202T000000.json").write_text(json.dumps(
        {"skill": "sk", "ran_at": 123, "all_passed": True}),
        encoding="utf-8")
    latest = evals.latest_report("sk", archive_dir=tmp_path)
    assert latest is not None
    assert latest["ran_at"] == "2026-12-01T00:00:00+00:00"


# ================= graph 6：同义词边二次作废 =================

def test_graph_synonym_edge_can_be_invalidated_twice():
    """同义词边作废 → 重连 → 再作废：第二次必须废得掉当前
    有效边（旧实现取第一条同型边、撞上旧作废边就放弃）。"""
    g = MemoryGraph()
    assert g.add_synonym_edge("猫", "咪咪", scope="s1", valid_at=T1) is True
    a, b = entity_node_id("猫"), entity_node_id("咪咪")
    assert g.invalidate_edge(a, b, "synonym", T1, reason="第一次") is True
    assert g.add_synonym_edge("猫", "咪咪", scope="s1", valid_at=T1) is True
    assert g.invalidate_edge(a, b, "synonym", T2, reason="第二次") is True
    valid = [e for e in g.edges
             if e["kind"] == "synonym" and not e.get("invalid_at")]
    assert valid == []
    history = g.edge_history(a, b, kind="synonym")
    assert len(history) == 2
    assert all(e.get("invalid_at") for e in history)


def test_graph_invalidate_edge_scope_targets_one_scope():
    """同对实体两个作用域各一条有效边：带 scope 作废只废
    指定的那条，另一条不受影响。"""
    g = MemoryGraph()
    assert g.add_synonym_edge("猫", "咪咪", scope="s1", valid_at=T1) is True
    assert g.add_synonym_edge("猫", "咪咪", scope="s2", valid_at=T1) is True
    a, b = entity_node_id("猫"), entity_node_id("咪咪")
    assert g.invalidate_edge(a, b, "synonym", T2, scope="s2") is True
    by_scope = {e["scope"]: e for e in g.edges if e["kind"] == "synonym"}
    assert by_scope["s2"].get("invalid_at") == T2
    assert not by_scope["s1"].get("invalid_at")


# ================= graph 7：显式作废不许被同步冲掉 =================

def test_graph_sync_validity_keeps_explicit_invalidation():
    """关系边被显式作废后，两端记忆都 current 的状态同步
    不许把 invalid_at 清掉——显式作废是决定，不是状态。"""
    g = MemoryGraph()
    g.add_memory("kA", "甲", [("妈妈", "person")], valid_at=T1, source_seq=1)
    g.add_memory("kB", "乙", [("姐姐", "person")], valid_at=T1, source_seq=2)
    assert g.add_relation("kA", "kB", "related") is True
    a, b = memory_node_id("kA"), memory_node_id("kB")
    assert g.invalidate_edge(a, b, "related", T1, reason="人工否掉") is True
    g.sync_validity(
        {"kA": _ledger.LEDGER_STATE_CURRENT,
         "kB": _ledger.LEDGER_STATE_CURRENT},
        {},
    )
    edge = next(e for e in g.edges if e["kind"] == "related")
    assert edge["invalid_at"] == T1


def test_graph_sync_validity_still_revives_state_invalidation():
    """对照组：因记忆状态标的失效（没有显式标记），记忆复活
    后同步照常清零——#7 的修法不许把 D1 的复活口径堵死。"""
    g = MemoryGraph()
    g.add_memory("kA", "甲", [("妈妈", "person")], valid_at=T1, source_seq=1)
    g.add_memory("kB", "乙", [("姐姐", "person")], valid_at=T1, source_seq=2)
    assert g.add_relation("kA", "kB", "related") is True
    g.sync_validity(
        {"kA": _ledger.LEDGER_STATE_SUPERSEDED,
         "kB": _ledger.LEDGER_STATE_CURRENT},
        {"kA": T2},
    )
    edge = next(e for e in g.edges if e["kind"] == "related")
    assert edge["invalid_at"] == T2
    g.sync_validity(
        {"kA": _ledger.LEDGER_STATE_CURRENT,
         "kB": _ledger.LEDGER_STATE_CURRENT},
        {},
    )
    assert edge["invalid_at"] is None


# ================= graph 8：共现边留历史 =================

def test_graph_cooccurrence_invalidation_keeps_history():
    """最后一条贡献共现的记忆失效后：共现边不许删——
    edges_at(失效前) 必须还能查到它，edges_at(失效时) 查
    不到，现行权重清掉；记忆复活后边和权重一起恢复。"""
    g = MemoryGraph()
    g.add_memory("kA", "妈妈喝咖啡",
                 [("妈妈", "person"), ("咖啡", "thing")],
                 valid_at=T1, source_seq=1)
    assert len(g.edges_at(T1, kind="cooccurs")) == 1
    g.mark_invalid("kA", T2)
    assert len(g.edges_at(T1, kind="cooccurs")) == 1
    assert len(g.edges_at(T2, kind="cooccurs")) == 0
    edge = next(e for e in g.edges if e["kind"] == "cooccurs")
    assert edge["invalid_at"] == T2
    assert edge.get("weight") is None
    g.sync_validity({"kA": _ledger.LEDGER_STATE_CURRENT}, {})
    assert len(g.edges_at(T2, kind="cooccurs")) == 1
    edge = next(e for e in g.edges if e["kind"] == "cooccurs")
    assert edge["invalid_at"] is None
    assert edge["weight"] == 1


# ================= graph 9：PPR 入边终点 =================

def test_graph_ppr_reaches_directed_sink():
    """最小图：两条无实体的记忆 + 一条 a→b 取代边。以 a 为
    种子跑 PPR，b 必须拿到分数（旧实现回写只遍历邻接表键，
    只有入边的 b 永远进不了结果）；一跳扩展作对照。"""
    g = MemoryGraph()
    g.add_memory("kA", "旧", [], valid_at=T1, source_seq=1)
    g.add_memory("kB", "新", [], valid_at=T1, source_seq=2)
    assert g.add_relation("kA", "kB", "supersede") is True
    out = g.ppr([], memory_seed_scores={"kA": 1.0})
    assert "kB" in out and out["kB"] > 0
    assert g.expand_one_hop(seed_keys=["kA"]) == {"kB": 1.0}


# ================= reach 10：gh 搜索词隔离 =================

def test_reach_github_search_rejects_dash_query(monkeypatch):
    """搜索词以 - 开头直接拒，不许进 gh 的选项解析位置。"""
    called = []
    monkeypatch.setattr(
        reach_tool, "_run_cli_json",
        lambda argv, timeout=60, **kw: called.append(argv) or [])
    out = reach_tool._github_search({"query": "--help"})
    assert out["ok"] is False
    assert "不能以 - 开头" in out["error"]
    assert called == []


def test_reach_github_search_query_isolated_by_double_dash(monkeypatch):
    """正常搜索词：argv 里选项在前、-- 隔离、搜索词在最后，
    保证整段文本只作搜索词用。"""
    seen = {}

    def fake_json(argv, timeout=60):
        seen["argv"] = list(argv)
        return []

    monkeypatch.setattr(reach_tool, "_run_cli_json", fake_json)
    out = reach_tool._github_search({"query": "personal agent"})
    assert out["ok"] is True
    argv = seen["argv"]
    assert argv[:3] == ["gh", "search", "repos"]
    assert argv[-2:] == ["--", "personal agent"]


# ================= reach 11：输出限量回读 =================

def test_reach_spawn_reads_output_through_files(monkeypatch):
    """_spawn 不许再用 capture_output 全量缓冲：输出必须经
    文件中转（run 的 kwargs 里 stdout/stderr 是文件对象），
    内存里只回读上限以内的部分。"""
    seen_kw = {}

    def fake_run(argv, **kw):
        seen_kw.update(kw)
        return subprocess.CompletedProcess(argv, 0, None, None)

    monkeypatch.setattr(reach_tool.subprocess, "run", fake_run)
    proc = reach_tool._spawn(["whatever", "--version"], 10, "utf-8", "whatever")
    assert proc.returncode == 0
    assert proc.stdout == ""
    assert hasattr(seen_kw.get("stdout"), "read")
    assert hasattr(seen_kw.get("stderr"), "read")
    assert "capture_output" not in seen_kw


def test_reach_spawn_bounds_flooded_output(monkeypatch):
    """真跑一个海量输出的子进程：返回文本被上限截住、
    进程不许因输出没地方去而挂死。"""
    monkeypatch.setattr(reach_tool.shutil, "which", lambda name: name)
    out = reach_tool._run_cli(
        [sys.executable, "-c", "print('x' * 600000)"], timeout=30)
    assert len(out) <= reach_tool._MAX_OUTPUT_CHARS
    assert set(out) == {"x"}


def test_reach_spawn_timeout_still_tool_error(monkeypatch):
    """限量回读后超时口径不变：翻译成 ToolError 说清秒数。"""
    def fake_run(argv, **kw):
        raise subprocess.TimeoutExpired(cmd="yt-dlp", timeout=10)

    monkeypatch.setattr(reach_tool.subprocess, "run", fake_run)
    with pytest.raises(ToolError) as excinfo:
        reach_tool._spawn(["yt-dlp", "--version"], 10, "utf-8", "yt-dlp")
    assert "10 秒" in str(excinfo.value)


def test_reach_spawn_nonzero_exit_tail_uses_stderr(monkeypatch):
    """非零退出报错仍带 stderr 尾巴（限量回读后口径不变）。"""
    def fake_run(argv, **kw):
        return subprocess.CompletedProcess(argv, 3, "输出", "上游自己的错")

    monkeypatch.setattr(reach_tool.subprocess, "run", fake_run)
    monkeypatch.setattr(reach_tool.shutil, "which", lambda name: "/fake/" + name)
    with pytest.raises(ToolError) as excinfo:
        reach_tool._run_cli(["yt-dlp", "--version"], timeout=10)
    assert "报错退出（3）" in str(excinfo.value)
    assert "上游自己的错" in str(excinfo.value)
