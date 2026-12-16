# manage.py（十二服务管理命令：start / stop / status / logs）
# 作用：仓库内的统一管理入口（工具层＋MCP 块顺带项，2026-12-01）。
# 以前 start/stop 只有前台运行＋Ctrl+C，status 只有活着时才能查
# 的 /api/status，logs 要靠人记路径——这里把四件日常动作收成
# 一条命令：python manage.py start|stop|status|logs。
#
# 与生产启动链的关系（重要，别搞混）：
#   - 笔记本生产环境里，服务是 Windows 计划任务 shier2start 拉
#     D:\start_shier2.bat 起的（仓库外资产，本脚本不替代它、更
#     不修改它）：Windows 上 start 就是 schtasks /run 调它，
#     stop 先 schtasks /end 再按 PID 兜底；
#   - 绝不用“SSH 会话里 Start-Process 拉起”那条路——那种进程
#     会随会话回收静默死掉（吃过亏的既定教训）；
#   - Linux/开发环境没有计划任务，start 用独立会话脱离式拉起
#     python -m web.server，PID 记在 .manage/server.pid。
# stop 的诚实说明：脱离式进程收不到 Ctrl+C，停它只能发信号/
#   taskkill——Web 服务的干净关机收尾（提交待定记忆等）挂在
#   KeyboardInterrupt 路上，信号停可能跳过那步。所以 stop 会先
#   温和停、等不到才强停，并在输出里写明用的哪种；能在控制台
#   前台跑时，Ctrl+C 仍是最稳的停法。
# logs：合并看 logs/agent.log（主日志）与 .audit/audit.log
#   （工具审计）的尾部，--audit 只看审计，-n 调行数。

import argparse
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PID_FILE = ROOT / ".manage" / "server.pid"
AGENT_LOG = ROOT / "logs" / "agent.log"
AUDIT_LOG = ROOT / ".audit" / "audit.log"
TASK_NAME = "shier2start"
IS_WINDOWS = os.name == "nt"


def _port():
    try:
        return int(os.environ.get("AGENT_WEB_PORT", "8000"))
    except ValueError:
        return 8000


def _host():
    return os.environ.get("AGENT_WEB_HOST", "127.0.0.1")


def _read_pid():
    try:
        return int(PID_FILE.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None


def _write_pid(pid):
    PID_FILE.parent.mkdir(parents=True, exist_ok=True)
    PID_FILE.write_text(str(pid), encoding="utf-8")


def _pid_alive(pid):
    if pid is None:
        return False
    if IS_WINDOWS:
        try:
            out = subprocess.run(
                ["tasklist", "/FI", f"PID eq {pid}", "/NH"],
                capture_output=True, text=True, timeout=15,
            )
            return any(
                len(parts) >= 2 and parts[1] == str(pid)
                for parts in (line.split() for line in out.stdout.splitlines())
            )
        except (OSError, subprocess.TimeoutExpired):
            return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def _http_status():
    """查 /api/status（服务活着时的业务状态），查不到返回 None。"""
    url = f"http://{_host()}:{_port()}/api/status"
    try:
        with urllib.request.urlopen(url, timeout=5) as response:
            return json.loads(response.read().decode("utf-8"))
    except Exception:
        return None


def _task_exists():
    if not IS_WINDOWS:
        return False
    try:
        out = subprocess.run(
            ["schtasks", "/query", "/tn", TASK_NAME],
            capture_output=True, text=True, timeout=15,
        )
        return out.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


# ---------- start ----------

def cmd_start(_args):
    if _http_status() is not None:
        print(f"服务已经在跑（http://{_host()}:{_port()} 能查到状态），不用重复启动。")
        return 0
    if IS_WINDOWS:
        if not _task_exists():
            print(
                f"没找到计划任务 {TASK_NAME}：生产启动链不在仓库里，"
                "先按运维记录把计划任务建好，再用本命令 start"
                "（它只负责调 schtasks /run，不裸拉进程）。"
            )
            return 1
        out = subprocess.run(
            ["schtasks", "/run", "/tn", TASK_NAME],
            capture_output=True, text=True, timeout=30,
        )
        if out.returncode != 0:
            print(f"schtasks /run 失败：{out.stdout} {out.stderr}".strip())
            return 1
        print(f"已通过计划任务 {TASK_NAME} 拉起服务，稍等几秒用 status 复查。")
        return 0
    # Linux/开发：独立会话脱离式拉起，PID 落盘。
    stdout_log = ROOT / "logs" / "server-stdout.log"
    stdout_log.parent.mkdir(parents=True, exist_ok=True)
    with open(stdout_log, "ab") as handle:
        proc = subprocess.Popen(
            [sys.executable, "-m", "web.server"],
            cwd=str(ROOT),
            stdout=handle,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
    _write_pid(proc.pid)
    print(f"服务已脱离式拉起：PID {proc.pid}，输出写 {stdout_log}。")
    return 0


# ---------- stop ----------

def cmd_stop(_args):
    stopped = False
    if IS_WINDOWS and _task_exists():
        out = subprocess.run(
            ["schtasks", "/end", "/tn", TASK_NAME],
            capture_output=True, text=True, timeout=30,
        )
        if out.returncode == 0:
            stopped = True
            print(f"已结束计划任务 {TASK_NAME} 的运行实例。")
    pid = _read_pid()
    if pid is not None and _pid_alive(pid):
        if IS_WINDOWS:
            subprocess.run(
                ["taskkill", "/PID", str(pid)],
                capture_output=True, timeout=30,
            )
            for _ in range(20):
                if not _pid_alive(pid):
                    break
                time.sleep(0.5)
            if _pid_alive(pid):
                subprocess.run(
                    ["taskkill", "/F", "/T", "/PID", str(pid)],
                    capture_output=True, timeout=30,
                )
                print(f"温和停没停下来，已强停 PID {pid}（可能跳过关机收尾，前台跑时请优先 Ctrl+C）。")
            else:
                print(f"已停下 PID {pid}。")
        else:
            os.kill(pid, signal.SIGTERM)
            for _ in range(20):
                if not _pid_alive(pid):
                    break
                time.sleep(0.5)
            if _pid_alive(pid):
                os.kill(pid, signal.SIGKILL)
                print(f"SIGTERM 没停下来，已 SIGKILL PID {pid}（可能跳过关机收尾，前台跑时请优先 Ctrl+C）。")
            else:
                print(f"已停下 PID {pid}。")
        stopped = True
    try:
        PID_FILE.unlink()
    except OSError:
        pass
    if not stopped:
        print("没有在跑的服务可停（没查到计划任务实例，也没有活着的 PID 记录）。")
        return 1
    return 0


# ---------- status ----------

def cmd_status(_args):
    pid = _read_pid()
    alive = _pid_alive(pid) if pid else False
    print(f"进程：{'在跑' if alive else '没在跑（按 PID 记录）'}"
          + (f"，PID {pid}" if pid else "，无 PID 记录"))
    if IS_WINDOWS:
        print(f"计划任务 {TASK_NAME}：{'存在' if _task_exists() else '不存在'}")
    try:
        head = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(ROOT), capture_output=True, text=True, timeout=15,
        )
        if head.returncode == 0:
            print(f"仓库 HEAD：{head.stdout.strip()}")
    except (OSError, subprocess.TimeoutExpired):
        pass
    status = _http_status()
    if status is None:
        print(f"接口：http://{_host()}:{_port()}/api/status 查不到（服务没起或端口不对）。")
    else:
        print(f"接口：http://{_host()}:{_port()}/api/status 正常")
        print(json.dumps(status, ensure_ascii=False, indent=1)[:1000])
    return 0 if (alive or status is not None) else 1


# ---------- logs ----------

def _tail(path, lines):
    if not path.is_file():
        return [f"（没有这个日志文件：{path}）"]
    try:
        content = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as exc:
        return [f"（读不了：{exc}）"]
    return content[-lines:]


def cmd_logs(args):
    if not args.audit:
        print(f"== 主日志 {AGENT_LOG}（尾 {args.lines} 行）==")
        print("\n".join(_tail(AGENT_LOG, args.lines)))
    if args.audit or not args.main_only:
        print(f"== 审计日志 {AUDIT_LOG}（尾 {args.lines} 行）==")
        print("\n".join(_tail(AUDIT_LOG, args.lines)))
    return 0


def cmd_skills(args):
    """技能生成器状态：草稿区在哪、各状态几份、谁在等人工点头。

    只读查询，不生成、不批准——生成走程序接线，批准是人工动作。
    """
    import json as _json

    from skills.autogen import SkillAutogen, default_drafts_root

    root = args.root or str(default_drafts_root())
    status = SkillAutogen(root).status()
    print(_json.dumps(status, ensure_ascii=False, indent=2))
    return 0


def cmd_corrections(args):
    """纠正闭环·待提炼清单：审阅方审阅用，只读列出（默认只列待提炼）。

    提炼和入壳是审阅方的人工步（经 persona_shell 追加通道），这里
    不提炼、不入壳、不改状态。
    """
    from memory.correction_inbox import CorrectionInbox, default_inbox_path

    inbox = CorrectionInbox(default_inbox_path())
    entries = inbox.list_entries() if args.all else inbox.list_pending()
    if not entries:
        print("（没有待提炼的不满记录）" if not args.all else "（清单是空的）")
        return 0
    for e in entries:
        print(
            f"{e.get('ts', '')}  {e['id']}  [{e.get('category')}]  "
            f"status={e.get('status')}  conv={e.get('conversation_key')}"
        )
        print(f"  用户：{e.get('user_text')}")
        prev = (e.get("prev_assistant_text") or "").replace("\n", " ")
        if prev:
            print(f"  十二上一轮：{prev[:120]}")
        if e.get("note"):
            print(f"  备注：{e['note']}")
        if e.get("rule_id"):
            print(f"  已入壳规矩：{e['rule_id']}")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="十二服务管理：start / stop / status / logs / skills"
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("start", help="启动服务（Windows 走计划任务 shier2start）")
    sub.add_parser("stop", help="停止服务（先温和、后强停，会说明用的哪种）")
    sub.add_parser("status", help="进程 + 计划任务 + 版本 + /api/status")
    skills = sub.add_parser("skills", help="技能生成器状态（草稿/待转正队列，只读）")
    corrections = sub.add_parser(
        "corrections", help="纠正闭环待提炼清单（用户 的不满记录，只读）"
    )
    corrections.add_argument("--all", action="store_true", help="连已处理的也列")
    skills.add_argument("--root", default=None, help="草稿区目录（默认仓库 skill_drafts/）")
    logs = sub.add_parser("logs", help="看主日志与审计日志的尾部")
    logs.add_argument("-n", "--lines", type=int, default=50, help="看尾多少行（默认 50）")
    logs.add_argument("--audit", action="store_true", help="只看审计日志")
    logs.add_argument("--main-only", action="store_true", help="只看主日志")
    args = parser.parse_args(argv)
    handler = {
        "start": cmd_start,
        "stop": cmd_stop,
        "status": cmd_status,
        "logs": cmd_logs,
        "skills": cmd_skills,
        "corrections": cmd_corrections,
    }[args.command]
    return handler(args)


if __name__ == "__main__":
    raise SystemExit(main())
