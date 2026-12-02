# tools/timers.py（通用定时器服务：用户/模型可建的定时任务）
# 作用：给十二补上“能新建、列出、暂停、取消的通用定时器”
#   （工具层＋MCP 块件 3，2026-12-01）。服务内原有的
#   MemoryMaintenanceScheduler 是写死任务的维护调度（衰减/自检/
#   备份/影子批次），动不了它来跑用户任务；这里按它的同一套路
#   （状态落盘 JSON、守护线程 tick、到期才跑、启动补跑、单任务
#   异常不带崩服务）另起一个通用定时器服务，两个调度各管各的。
#
# 载荷边界（第一版，从严）：
#   - remind：到点记一条“已触发”记录（带标题和留言），出现在
#     list_timers 的结果和服务日志里——提醒的出口就是十二自己，
#     它下轮对话能看到哪些提醒触发过；
#   - tool：到点调一个已登记工具，但只许“安全子集”——登记为
#     low 风险、不需确认、无副作用的只读工具（如 search、
#     search_memories、fetch_url）。建的时候查一遍、触发时再查
#     一遍（防工具登记在中间被改），不在子集里的一律拒绝执行，
#     并把拒绝原因记进这条定时器的历史。
#   要确认的、会改东西的工具永远不能挂到定时器上无人值守地跑。
#
# 持久化：状态文件 JSON（临时文件＋原子替换），进程重启后
#   active 的定时器还在；错过的（关机期间到点的）启动后第一次
#   tick 就补跑（BOOS 2026-11-23 定的错过补跑口径）。
# 周期任务：repeat_seconds>0 时触发后顺延到下一个未来时刻
#   （按步长跳过已错过的周期，不连环补跑）。
#
# letter36 评审修复（2026-12-01）：
#   - 落盘失败不许假成功：_save 返回成败，create/改状态存不上就
#     回滚并报错；状态文件损坏时改名隔离（.corrupt-<时间戳>），
#     不静默当空、更不许下一次保存把原内容覆盖没（F4/F5）；
#   - 并发 tick 不许重复触发同一条：run_due 选中即占位
#     （_firing），执行前再复查状态，占位期间被取消/暂停的
#     跳过执行（F2/F3）；坏形状的单条记录跳过，不许阻断整轮
#     触发（F6）；
#   - tool 载荷的上下文：触发跑在守护线程里，是空上下文，读不到
#     请求线程里用 ContextVar 绑的东西（如记忆库），
#     search_memories 这类工具在定时器里恒报“没启用”（F7）。
#     宿主可以给服务一个 context_factory（零参、返回上下文
#     管理器），触发 tool 载荷时先进它把绑定绑回去——生产端
#     web/server.py 的 start_tool_services 就用它绑本进程的
#     记忆库。没给 factory 时行为不变（载荷自己报没绑定）。
#
# 补修（2026-12-02，缓议 F8）：
#   - 多实例同开一个状态文件不再互相覆盖：_save 写前先读盘
#     按 id 合并（本实例条目优先、盘上独有条目保留），盘上
#     内容坏了/读不了时拒绝保存，绝不整体覆盖。

import json
import logging
import os
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from tools.tool_registry import get_tool

logger = logging.getLogger(__name__)

_STATE_VERSION = 1
_HISTORY_KEEP = 20


def _now_iso(ts=None):
    moment = datetime.fromtimestamp(ts if ts is not None else time.time(), tz=timezone.utc)
    return moment.isoformat(timespec="seconds")


def parse_run_at(value):
    """把 run_at 解析成 epoch 秒。收 ISO 8601 字符串（带时区；
    不带时区按 UTC）或数字（直接当 epoch 秒）。解析不了返回 None。"""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            return float(text)
        except ValueError:
            pass
        try:
            moment = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            return None
        if moment.tzinfo is None:
            moment = moment.replace(tzinfo=timezone.utc)
        return moment.timestamp()
    return None


def _is_due_entry(timer, now):
    """一条记录是不是“到点的 active 定时器”。坏形状（不是字典、
    缺 status、run_at 解析不了）一律 False——跳过它，别让它抛
    异常阻断整轮触发（F6）。"""
    if not isinstance(timer, dict):
        return False
    if timer.get("status") != "active":
        return False
    try:
        return float(timer.get("run_at")) <= now
    except (TypeError, ValueError):
        return False


def is_safe_timer_tool(tool_name):
    """这个工具在不在定时器的安全子集里（low、不确认、无副作用）。"""
    tool = get_tool(tool_name)
    if tool is None:
        return False, f"工具 {tool_name} 没有登记。"
    if tool["risk_level"] != "low" or tool["needs_confirmation"] or not tool.get("side_effect_free", False):
        return False, (
            f"工具 {tool_name} 不在定时器安全子集里（只许 low 风险、"
            "不需确认、无副作用的只读工具无人值守地跑）。"
        )
    if tool.get("tier2"):
        return False, f"工具 {tool_name} 在禁令里。"
    return True, ""


class TimerService:
    """通用定时器服务：状态落盘＋守护线程到期触发。

    gateway：触发 tool 载荷时走它执行（不传时新建默认 ToolGateway）。
    tick_seconds：守护线程检查节奏（默认 15 秒）。
    autostart：True 时构造即起线程（生产）；测试传 False，用
    run_due() 手动推进。
    context_factory：零参、返回上下文管理器的工厂；触发 tool
    载荷时先进它再执行——守护线程是空上下文，宿主靠它把
    ContextVar 绑定（如记忆库）绑回触发线程（F7，见文件头）。"""

    def __init__(self, state_path, gateway=None, tick_seconds=15,
                 autostart=True, context_factory=None):
        self.state_path = Path(state_path)
        self._gateway = gateway
        self._tick = max(1.0, float(tick_seconds))
        self._context_factory = context_factory
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self._firing = set()  # 正在触发中的定时器 id（防并发重复触发，F2）
        self._timers = self._load()
        if autostart:
            self.start()

    # ---------- 状态落盘 ----------

    def _read_disk_timers(self):
        """读状态文件，返回 (状态, 定时器列表)。状态四种：
        "ok" 读到了合法状态；"missing" 文件还不存在（正常空）；
        "corrupt" 文件在但内容坏了（解析不了/形状不对）；
        "unreadable" 文件在但读出错（OSError）。
        这里只读不处理：构造时怎么处置（隔离/当空）由 _load 定，
        保存时怎么处置（拒绝覆盖）由 _save 定（F8）。"""
        try:
            raw = self.state_path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return "missing", []
        except OSError:
            return "unreadable", []
        try:
            data = json.loads(raw)
        except ValueError:
            return "corrupt", []
        timers = data.get("timers") if isinstance(data, dict) else None
        if isinstance(timers, list):
            return "ok", timers
        return "corrupt", []

    def _load(self):
        status, timers = self._read_disk_timers()
        if status == "ok":
            return timers
        if status == "missing":
            return []  # 还没建过任何定时器，正常空状态
        if status == "unreadable":
            logger.warning(
                "定时器状态文件读不了：%s", self.state_path, exc_info=True
            )
            return []
        # 文件在、但内容坏了（解析不了/形状不对）：不许静默当空——
        # 当空之后下一次 _save 会把原文件直接覆盖，原有定时器
        # 不可恢复（F5）。先把原文件改名隔离，再从空状态启动。
        self._quarantine_broken_state()
        return []

    def _quarantine_broken_state(self):
        """把损坏的状态文件改名隔离（<文件名>.corrupt-<时间戳>）：
        原内容留在隔离文件里能人工找回，服务从空状态继续跑。
        隔离本身失败只记日志，不许把服务构造拖崩。"""
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")
        target = self.state_path.with_name(
            f"{self.state_path.name}.corrupt-{stamp}"
        )
        try:
            os.replace(self.state_path, target)
            logger.warning(
                "定时器状态文件已损坏，原文件隔离到 %s，从空状态启动。",
                target,
            )
        except OSError:
            logger.warning(
                "定时器状态文件已损坏且隔离失败：%s",
                self.state_path, exc_info=True,
            )

    def _save(self):
        """写状态文件：成功返回 True，失败记日志返回 False。
        调用方（create/改状态）必须看返回值——存不上不许假装
        成功，不然重启后任务静默丢失（F4）。
        多实例口径（F8）：写之前先读一遍盘，把盘上有、本实例
        内存里没有的条目并进来（按 id 对账，本实例的条目优先），
        再整体写回——两个实例同开一个状态文件时，后写的不会把
        先写的冲掉。盘上内容坏了/读不了时拒绝这次保存：宁可这
        次存不上报错，也不许拿内存整体覆盖掉盘上读不懂的内容。"""
        status, disk_timers = self._read_disk_timers()
        if status in ("corrupt", "unreadable"):
            logger.warning(
                "定时器状态文件读不回来（%s），这次保存取消，"
                "不许覆盖盘上内容：%s", status, self.state_path,
            )
            return False
        merged = list(self._timers)
        known_ids = {
            t.get("id") for t in merged if isinstance(t, dict)
        }
        for entry in disk_timers:
            entry_id = entry.get("id") if isinstance(entry, dict) else None
            if entry_id is None or entry_id not in known_ids:
                merged.append(entry)
                if entry_id is not None:
                    known_ids.add(entry_id)
        try:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.state_path.with_suffix(self.state_path.suffix + ".tmp")
            tmp.write_text(
                json.dumps(
                    {"version": _STATE_VERSION, "timers": merged},
                    ensure_ascii=False, indent=1,
                ),
                encoding="utf-8",
            )
            os.replace(tmp, self.state_path)
        except Exception:
            logger.warning("定时器状态写不进去：重启后可能丢定时器。", exc_info=True)
            return False
        self._timers = merged
        return True

    # ---------- CRUD ----------

    def create(self, title, run_at, payload, repeat_seconds=None):
        """新建一条定时器，返回定时器记录。参数不对抛 ValueError。"""
        title = (title or "").strip()
        if not title:
            raise ValueError("定时器标题是空的。")
        if run_at is None:
            raise ValueError("run_at 解析不了，给 ISO 时间（如 2026-12-02T09:00:00+08:00）或秒数。")
        if not isinstance(payload, dict) or payload.get("type") not in ("remind", "tool"):
            raise ValueError("载荷只认 remind（提醒）或 tool（到点调只读工具）。")
        if payload["type"] == "tool":
            ok, reason = is_safe_timer_tool(payload.get("tool_name") or "")
            if not ok:
                raise ValueError(reason)
        if repeat_seconds is not None:
            try:
                repeat_seconds = float(repeat_seconds)
            except (TypeError, ValueError):
                raise ValueError("repeat_seconds 必须是秒数。")
            if repeat_seconds < 60:
                raise ValueError("周期任务最短间隔 60 秒。")
        timer = {
            "id": uuid.uuid4().hex[:12],
            "title": title,
            "run_at": float(run_at),
            "run_at_iso": _now_iso(float(run_at)),
            "repeat_seconds": repeat_seconds,
            "payload": payload,
            "status": "active",
            "created_at": _now_iso(),
            "last_run_at": None,
            "last_result": None,
            "history": [],
        }
        with self._lock:
            self._timers.append(timer)
            if not self._save():
                # 没落盘就回滚：不许返回一条“建好了”的记录，
                # 它重启就会丢，等于骗调用方（F4）。
                self._timers.remove(timer)
                raise ValueError(
                    "定时器存不下去（状态文件写失败），这条没建上。"
                )
        return dict(timer)

    def list(self, include_finished=True):
        with self._lock:
            timers = [dict(t) for t in self._timers]
        if not include_finished:
            timers = [t for t in timers if t.get("status") in ("active", "paused")]
        return timers

    def _find(self, timer_id):
        for timer in self._timers:
            if isinstance(timer, dict) and timer.get("id") == timer_id:
                return timer
        return None

    def pause(self, timer_id):
        return self._set_status(timer_id, "paused", ("active",))

    def resume(self, timer_id):
        return self._set_status(timer_id, "active", ("paused",))

    def cancel(self, timer_id):
        return self._set_status(timer_id, "cancelled", ("active", "paused"))

    def _set_status(self, timer_id, status, from_statuses):
        with self._lock:
            timer = self._find(timer_id)
            if timer is None:
                raise ValueError(f"没有这条定时器：{timer_id}")
            if timer.get("status") not in from_statuses:
                raise ValueError(
                    f"这条定时器现在是 {timer.get('status')}，不能改成 {status}。"
                )
            old_status = timer.get("status")
            timer["status"] = status
            if not self._save():
                timer["status"] = old_status  # 存不上就回滚，别假装改了
                raise ValueError("定时器状态存不下去，这次修改没生效。")
            return dict(timer)

    # ---------- 触发 ----------

    def run_due(self, now=None):
        """触发所有到点的 active 定时器，返回触发记录列表。
        单条触发失败只记进它自己的历史，绝不带崩其他定时器和服务。
        并发口径：选中的定时器先记进 _firing 占位，另一个 tick
        （守护线程和手动推进并发）不会重复选它（F2）；真正执行
        前 _fire 再复查一次状态，占位期间被取消/暂停的跳过（F3）。
        坏形状的记录在这里就被 _is_due_entry 跳过，不抛异常（F6）。"""
        now = time.time() if now is None else float(now)
        fired = []
        with self._lock:
            due = []
            for timer in self._timers:
                if not _is_due_entry(timer, now):
                    continue
                timer_id = timer.get("id")
                if timer_id in self._firing:
                    continue
                self._firing.add(timer_id)
                due.append(timer)
        for timer in due:
            try:
                record = self._fire(timer, now)
            except Exception:  # noqa: BLE001 - 单条崩不许带崩整轮触发
                logger.warning(
                    "定时器触发出错：%s", timer.get("id"), exc_info=True
                )
                record = {
                    "timer_id": timer.get("id"),
                    "title": timer.get("title") or "",
                    "ok": False,
                    "kind": "error",
                    "error": "触发时出错，见服务日志。",
                }
            finally:
                with self._lock:
                    self._firing.discard(timer.get("id"))
            fired.append(record)
        return fired

    def _fire(self, timer, now):
        timer_id = timer.get("id")
        # 执行前复查状态：从 run_due 选中到真正执行之间被取消/
        # 暂停的，不许执行（F3）——取消必须算数。
        with self._lock:
            current = self._find(timer_id)
            if current is None or current.get("status") != "active":
                return {
                    "timer_id": timer_id,
                    "title": timer.get("title") or "",
                    "ok": False,
                    "kind": "skipped",
                    "error": "触发前这条定时器已被取消或暂停，跳过执行。",
                }
        payload = timer.get("payload") or {}
        if payload.get("type") == "tool":
            result = self._run_tool_payload(timer, payload)
        else:
            result = {
                "ok": True,
                "kind": "remind",
                "message": payload.get("message") or timer.get("title") or "",
            }
        with self._lock:
            current = self._find(timer_id)
            if current is None:
                return result
            current["last_run_at"] = _now_iso(now)
            current["last_result"] = result
            history = list(current.get("history") or [])
            history.append({"at": _now_iso(now), "result": result})
            current["history"] = history[-_HISTORY_KEEP:]
            # 执行期间被取消/暂停的：结果照记，但状态以取消/暂停
            # 为准——不许覆盖成 done、也不许顺延（F3）。
            if current.get("status") == "active":
                repeat = current.get("repeat_seconds")
                if repeat:
                    next_at = float(current["run_at"])
                    while next_at <= now:
                        next_at += float(repeat)
                    current["run_at"] = next_at
                    current["run_at_iso"] = _now_iso(next_at)
                else:
                    current["status"] = "done"
            self._save()
        logger.info("定时器触发：%s（%s）", timer.get("title"), timer_id)
        return {"timer_id": timer_id, "title": timer.get("title") or "", **result}

    def _run_tool_payload(self, timer, payload):
        tool_name = payload.get("tool_name") or ""
        ok, reason = is_safe_timer_tool(tool_name)
        if not ok:
            return {"ok": False, "kind": "tool", "tool": tool_name, "error": reason}
        gateway = self._gateway
        if gateway is None:
            from tools.tool_gateway import ToolGateway

            gateway = ToolGateway()
            self._gateway = gateway
        try:
            if self._context_factory is not None:
                # 触发线程是空上下文：先进宿主给的上下文把绑定
                # （如记忆库）绑回来，载荷工具才读得到（F7）。
                with self._context_factory():
                    outcome = gateway.execute(
                        tool_name, payload.get("args") or {},
                        task_id=f"timer:{timer.get('id')}",
                    )
            else:
                outcome = gateway.execute(
                    tool_name, payload.get("args") or {},
                    task_id=f"timer:{timer.get('id')}",
                )
        except Exception as exc:  # noqa: BLE001 - 触发失败记历史，不外抛
            return {"ok": False, "kind": "tool", "tool": tool_name, "error": f"执行出错：{exc}"}
        if outcome.get("decision") != "ok":
            return {
                "ok": False, "kind": "tool", "tool": tool_name,
                "error": outcome.get("reason") or f"网关决定：{outcome.get('decision')}",
            }
        result = outcome.get("result") or {}
        summary = result.get("data")
        try:
            summary = json.loads(json.dumps(summary, ensure_ascii=False, default=str)) 
        except (TypeError, ValueError):
            summary = str(summary)
        if isinstance(summary, str) and len(summary) > 500:
            summary = summary[:500] + "…"
        return {
            "ok": bool(result.get("ok")),
            "kind": "tool",
            "tool": tool_name,
            "error": result.get("error"),
            "data_summary": summary,
        }

    # ---------- 守护线程 ----------

    def start(self):
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._loop, name="timer-service", daemon=True
        )
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None

    def _loop(self):
        while not self._stop.wait(self._tick):
            try:
                self.run_due()
            except Exception:
                logger.warning("定时器 tick 出错，下一轮继续。", exc_info=True)


# ---------- 进程级单例绑定 ----------
# 定时器服务是进程级的守护服务（自己带线程和状态文件），不是
# 每轮对话的数据，所以用模块全局而不是 ContextVar——和维护调度
# 被服务进程持有是同一个道理。web/server.py 启动时 set 一次。

_SERVICE = None
_SERVICE_LOCK = threading.Lock()


def set_timer_service(service):
    global _SERVICE
    with _SERVICE_LOCK:
        _SERVICE = service
    return service


def get_timer_service():
    return _SERVICE


def ensure_default_timer_service():
    """没显式绑定时，懒建一个进程级默认服务（命令行入口用）：
    状态文件在环境变量 SHIER_TIMERS_STATE 指定的位置，没指定就
    放仓库 memory 目录。web/server.py 启动时会显式 set 它自己的
    （状态放记忆库旁边），显式绑定的永远优先，不会被默认覆盖。"""
    global _SERVICE
    with _SERVICE_LOCK:
        if _SERVICE is not None:
            return _SERVICE
        state_path = os.environ.get("SHIER_TIMERS_STATE")
        if not state_path:
            state_path = str(
                Path(__file__).resolve().parent.parent
                / "memory" / "timers_state.json"
            )
        _SERVICE = TimerService(state_path)
        return _SERVICE
