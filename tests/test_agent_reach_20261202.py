# tests/test_agent_reach_20261202.py（Agent-Reach 接入定向测试）
# 覆盖 tools/reach_tool.py 的 7 个只读工具：登记口径（low/不确认/
# 无副作用）、各上游输出的解析、字幕拼装、没装上游时的诚实报错、
# Bilibili 防御解析（JSON 与原文回退）、配套技能文件的格式合法性。
# 全部离线：上游 CLI 用替身（monkeypatch _run_cli/_run_cli_json），
# 字幕下载用假 requests.get，不真调、不花钱。

import json
from pathlib import Path

import pytest

from tools import reach_tool
from tools.audit import AuditLog
from tools.tool_gateway import ToolGateway
from tools.tool_registry import get_tool

_REACH_TOOLS = (
    "reach_doctor", "youtube_search", "youtube_video",
    "github_search", "github_repo", "bilibili_search", "bilibili_hot",
)


@pytest.fixture()
def gateway(tmp_path):
    reach_tool.register_reach_tools()
    return ToolGateway(audit_log=AuditLog(tmp_path / "audit.log"))


def test_reach_tools_registered_readonly(gateway):
    for name in _REACH_TOOLS:
        tool = get_tool(name)
        assert tool is not None, name
        assert tool["risk_level"] == "low", name
        assert tool["needs_confirmation"] is False, name
        assert tool["side_effect_free"] is True, name
        assert tool["replay_safe"] is True, name


def test_youtube_search_parses(monkeypatch):
    payload = {"entries": [
        {"id": "abc", "title": "教程一", "duration": 61,
         "channel": "频道甲", "view_count": 100},
        {"id": "def", "title": "教程二",
         "webpage_url": "https://www.youtube.com/watch?v=def"},
        "坏条目",
    ]}
    monkeypatch.setattr(reach_tool, "_run_cli_json", lambda argv, timeout=60: payload)
    out = reach_tool._youtube_search({"query": "Muse", "limit": 5})
    assert out["ok"] is True
    results = out["data"]["results"]
    assert len(results) == 2
    assert results[0]["url"] == "https://www.youtube.com/watch?v=abc"
    assert results[1]["url"].endswith("watch?v=def")


def test_youtube_video_with_transcript(monkeypatch):
    payload = {
        "title": "视频标题", "webpage_url": "https://youtu.be/x",
        "uploader": "UP", "duration": 120, "view_count": 7,
        "upload_date": "20261201", "description": "简介",
        "automatic_captions": {
            "en": [{"ext": "json3", "url": "https://caps.example/en"}],
        },
    }
    monkeypatch.setattr(reach_tool, "_run_cli_json", lambda argv, timeout=60: payload)

    class _Resp:
        @staticmethod
        def raise_for_status():
            return None

        @staticmethod
        def json():
            return {"events": [
                {"segs": [{"utf8": "你好"}, {"utf8": "世界"}]},
                {"segs": [{"utf8": "！"}]},
            ]}

    monkeypatch.setattr(reach_tool.requests, "get", lambda url, timeout=20: _Resp())
    out = reach_tool._youtube_video({"url": "https://youtu.be/x"})
    assert out["ok"] is True
    assert out["data"]["transcript"] == "你好世界！"


def test_youtube_video_without_captions_is_honest(monkeypatch):
    payload = {"title": "无字幕", "description": "", "subtitles": {},
               "automatic_captions": {}}
    monkeypatch.setattr(reach_tool, "_run_cli_json", lambda argv, timeout=60: payload)
    out = reach_tool._youtube_video({"url": "https://youtu.be/y"})
    assert out["ok"] is True
    assert out["data"]["transcript"] is None
    assert "没有可用" in out["data"]["transcript_note"]


def test_github_search_and_repo_parse(monkeypatch):
    def fake_json(argv, timeout=60):
        if argv[1] == "search":
            return [{"nameWithOwner": "HKUDS/nanobot", "description": "个人 Agent",
                     "stargazersCount": 50497, "url": "https://github.com/HKUDS/nanobot",
                     "updatedAt": "2026-12-01"}]
        return {"nameWithOwner": "HKUDS/nanobot", "description": "个人 Agent",
                "stargazersCount": 50497, "forkCount": 8792,
                "url": "https://github.com/HKUDS/nanobot",
                "primaryLanguage": {"name": "Python"},
                "licenseInfo": {"spdxId": "MIT"}, "updatedAt": "2026-12-01"}

    monkeypatch.setattr(reach_tool, "_run_cli_json", fake_json)
    found = reach_tool._github_search({"query": "personal agent"})
    assert found["ok"] is True
    assert found["data"]["results"][0]["stars"] == 50497
    repo = reach_tool._github_repo({"repo": "HKUDS/nanobot"})
    assert repo["ok"] is True
    assert repo["data"]["language"] == "Python"
    assert repo["data"]["license"] == "MIT"


def test_bilibili_json_and_raw_fallback(monkeypatch):
    monkeypatch.setattr(
        reach_tool, "_run_cli",
        lambda argv, timeout=60: json.dumps(
            [{"title": "Muse 更新", "bvid": "BV1xx", "author": "某UP", "play": 42}]
        ),
    )
    out = reach_tool._bilibili_search({"query": "Muse"})
    assert out["ok"] is True
    assert out["data"]["results"][0]["bvid"] == "BV1xx"

    monkeypatch.setattr(
        reach_tool, "_run_cli",
        lambda argv, timeout=60: "1. 热门视频甲\n2. 热门视频乙\n",
    )
    hot = reach_tool._bilibili_hot({"limit": 5})
    assert hot["ok"] is True
    assert "热门视频甲" in hot["data"]["raw_text"]


def test_bilibili_scalar_json_falls_back_to_raw(monkeypatch):
    # 标量 JSON 不是条目列表：不许崩，回原文（修复前 .get() 抛
    # AttributeError 且穿出工具函数）。
    for text in ("null", "42", '"字符串"', "true"):
        monkeypatch.setattr(
            reach_tool, "_run_cli", lambda argv, timeout=60, t=text: t,
        )
        out = reach_tool._bilibili_search({"query": "Muse"})
        assert out["ok"] is True, text
        assert out["data"]["raw_text"] == text.strip(), text
        assert "results" not in out["data"], text


def test_bilibili_unrecognized_shape_not_reported_empty(monkeypatch):
    # 平台错误对象、data.result 嵌套这类认不出的形状：回原文，
    # 不许误报成「搜过、没结果」（修复前返回 {"results": []}）。
    for payload in (
        {"code": -404, "message": "啥都木有"},
        {"data": {"result": [{"title": "嵌套条目"}]}},
        {"data": {"list": []}},
    ):
        monkeypatch.setattr(
            reach_tool, "_run_cli",
            lambda argv, timeout=60, p=payload: json.dumps(p, ensure_ascii=False),
        )
        out = reach_tool._bilibili_hot({"limit": 5})
        assert out["ok"] is True, payload
        assert "raw_text" in out["data"], payload
        assert "results" not in out["data"], payload


def test_bilibili_explicit_empty_list_is_empty(monkeypatch):
    # 只有明确的空列表才算结果为空。
    for text in ("[]", '{"data": []}', '{"results": []}'):
        monkeypatch.setattr(
            reach_tool, "_run_cli", lambda argv, timeout=60, t=text: t,
        )
        out = reach_tool._bilibili_search({"query": "Muse"})
        assert out["ok"] is True, text
        assert out["data"]["results"] == [], text


def test_bilibili_nonempty_unrecognizable_list_falls_back_to_raw(monkeypatch):
    # F3：列表非空但元素全不可识别（没有一条 dict）——认出 0 条
    # 不等于没结果，回原文，不许误报 {"results": []}。
    for payload in ([1, None], ["x"], {"data": [1, None]}):
        monkeypatch.setattr(
            reach_tool, "_run_cli",
            lambda argv, timeout=60, p=payload: json.dumps(p, ensure_ascii=False),
        )
        out = reach_tool._bilibili_search({"query": "Muse"})
        assert out["ok"] is True, payload
        assert "raw_text" in out["data"], payload
        assert "results" not in out["data"], payload


def test_bilibili_mixed_list_keeps_recognized_items(monkeypatch):
    # 混合列表：至少有一条可识别 dict 时，返回认出的条目，
    # 不可识别的元素跳过即可。
    payload = [{"title": "真条目", "bvid": "BV9zz"}, 1]
    monkeypatch.setattr(
        reach_tool, "_run_cli",
        lambda argv, timeout=60: json.dumps(payload, ensure_ascii=False),
    )
    out = reach_tool._bilibili_search({"query": "Muse"})
    assert out["ok"] is True
    assert len(out["data"]["results"]) == 1
    assert out["data"]["results"][0]["bvid"] == "BV9zz"


def test_bilibili_failure_code_with_empty_data_falls_back_to_raw(monkeypatch):
    # F4：带失败码但 data 是空列表——先判失败信号，回原文，
    # 不许当成正常空结果。success/ok 明确为 False 同理。
    for payload in (
        {"code": -404, "message": "啥都木有", "data": []},
        {"success": False, "data": []},
        {"ok": False, "results": []},
    ):
        monkeypatch.setattr(
            reach_tool, "_run_cli",
            lambda argv, timeout=60, p=payload: json.dumps(p, ensure_ascii=False),
        )
        out = reach_tool._bilibili_hot({"limit": 5})
        assert out["ok"] is True, payload
        assert "raw_text" in out["data"], payload
        assert "results" not in out["data"], payload


def test_bilibili_success_code_with_empty_data_is_empty(monkeypatch):
    # 成功码 + 空列表仍是正常的「结果为空」。
    for payload in ({"code": 0, "data": []}, {"code": 200, "data": []}):
        monkeypatch.setattr(
            reach_tool, "_run_cli",
            lambda argv, timeout=60, p=payload: json.dumps(p, ensure_ascii=False),
        )
        out = reach_tool._bilibili_search({"query": "Muse"})
        assert out["ok"] is True, payload
        assert out["data"]["results"] == [], payload


def test_github_repo_rejects_bad_format(monkeypatch):
    def _boom(argv, timeout=60):
        raise AssertionError("格式不对就不许调 gh")

    monkeypatch.setattr(reach_tool, "_run_cli_json", _boom)
    for repo in ("--help", "--hostname", "-h/x", "noslash", "a/b/c", "a b/c"):
        out = reach_tool._github_repo({"repo": repo})
        assert out["ok"] is False, repo
        assert "owner/repo" in out["error"], repo


def test_youtube_video_rejects_non_youtube_url(monkeypatch):
    def _boom(argv, timeout=60):
        raise AssertionError("不是 YouTube 链接就不许调 yt-dlp")

    monkeypatch.setattr(reach_tool, "_run_cli_json", _boom)
    for url in (
        "https://example.com/watch?v=x",
        "https://youtube.com.evil.com/watch?v=x",
        "https://notyoutube.com/watch?v=x",
        "ftp://youtu.be/x",
        "--help",
        "随便一句话",
    ):
        out = reach_tool._youtube_video({"url": url})
        assert out["ok"] is False, url
        assert "YouTube" in out["error"], url


def test_youtube_video_accepts_youtube_hosts(monkeypatch):
    payload = {"title": "标题", "description": "", "subtitles": {},
               "automatic_captions": {}}
    monkeypatch.setattr(reach_tool, "_run_cli_json", lambda argv, timeout=60: payload)
    for url in (
        "https://www.youtube.com/watch?v=abc",
        "https://youtube.com/watch?v=abc",
        "https://music.youtube.com/watch?v=abc",
        "https://youtu.be/abc",
    ):
        out = reach_tool._youtube_video({"url": url})
        assert out["ok"] is True, url


def test_search_query_leading_dash_rejected(monkeypatch):
    def _boom(argv, timeout=60):
        raise AssertionError("以 - 开头的搜索词不许调上游")

    monkeypatch.setattr(reach_tool, "_run_cli", _boom)
    monkeypatch.setattr(reach_tool, "_run_cli_json", _boom)
    out = reach_tool._bilibili_search({"query": "-热门"})
    assert out["ok"] is False
    out = reach_tool._youtube_search({"query": "--help"})
    assert out["ok"] is False


def test_missing_upstream_is_honest(monkeypatch):
    monkeypatch.setattr(reach_tool.shutil, "which", lambda name: None)
    out = reach_tool._youtube_search({"query": "x"})
    assert out["ok"] is False
    assert "没装 yt-dlp" in out["error"]


def test_doctor_reports(monkeypatch):
    monkeypatch.setattr(reach_tool.shutil, "which", lambda name: None)
    out = reach_tool._doctor({})
    assert out["ok"] is False
    assert "pip install agent-reach" in out["error"]

    monkeypatch.setattr(
        reach_tool.shutil, "which",
        lambda name: "/usr/bin/yt-dlp" if name == "yt-dlp" else None,
    )
    out = reach_tool._doctor({})
    assert out["ok"] is True
    assert out["data"]["available"] == ["yt-dlp"]
    assert out["data"]["upstreams"]["gh"]["installed"] is False


def test_reach_tool_via_gateway(gateway, monkeypatch):
    monkeypatch.setattr(
        reach_tool, "_run_cli_json",
        lambda argv, timeout=60: {"entries": []},
    )
    outcome = gateway.execute("youtube_search", {"query": "测试"})
    assert outcome["decision"] == "ok"
    assert outcome["result"]["ok"] is True


def test_bundled_skill_parses():
    from skills.skill_format import parse_skill_md

    skill_path = (
        Path(__file__).resolve().parent.parent
        / "bundled_skills" / "agent-reach" / "SKILL.md"
    )
    metadata, body = parse_skill_md(
        skill_path.read_text(encoding="utf-8"), dir_name="agent-reach"
    )
    assert metadata.name == "agent-reach"
    for name in _REACH_TOOLS:
        assert name in metadata.allowed_tools
    assert "只读" in body
