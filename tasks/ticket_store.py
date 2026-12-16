# tasks/ticket_store.py（任务工单＋认领锁：Paperclip 借鉴②③，2026-12-02）
# 作用：给十二、外部评审、审阅方三方协作的活一张正式工单：
#   - 工单带「为什么」（why：目标引用 goal_ref＋理由 reason）——
#     接活的人随时能看到这活是为了啥，不是只看标题瞎干
#     （Paperclip 的 Goal Alignment：任务挂上级目标）；
#   - 计划（plan）、卡点（blockers）、全过程记录（history）都
#     附在工单上，状态变化/备注/认领/运行记录一条不落；
#   - 认领锁（Paperclip 的 Atomic task checkout）：一张单同一
#     时间只许一个 worker 认领，防三方抢同一件活、重复劳动；
#     认领带 TTL，认领的人没了/卡死了，过期后别人能接管，
#     接管在 history 里留痕，不许悄悄抢。
#
# 和 tasks/task_store.py 的分工：那个存的是工具循环的运行状态
# （模型消息、确认卡，9 态状态机），这个存的是协作工单（谁在
# 干什么活、为什么干），两回事、两个文件，别混。
#
# 持久化与并发：和 task_store 同一套路——JSON 文件＋进程内按
# 路径共享锁＋跨进程锁文件＋唯一临时文件原子替换（直接复用
# task_store 的 _lock_for/_cross_process_lock/_replace_with_retry）。
# 所有改动都是「锁里读盘→改→写回」，多实例同开一个文件不会
# 互相覆盖（吸取定时器 F8 的教训，不搞内存合并那套）。

import os
import tempfile
import uuid
from datetime import datetime, timezone

from tasks.task_store import (
    _cross_process_lock,
    _lock_for,
    _replace_with_retry,
)

# 工单状态（6 种）。写错直接报错，不让脏状态混进文件。
TICKET_STATUSES = (
    "open",         # 已建单，没人认领
    "claimed",      # 已被认领，还没开工
    "in_progress",  # 正在干
    "blocked",      # 卡住了（卡点写在 blockers 里）
    "done",         # 干完了（终态，认领自动释放）
    "cancelled",    # 作废了（终态，认领自动释放）
)
TERMINAL_STATUSES = ("done", "cancelled")

# 合法状态转移表（update_status 专用，最小合理集）：
# - claimed 只许 claim_task 进入、release_task 退出，所以表里
#   没有任何一行以 claimed 为目标，也没有 claimed→open
#   （回 open 是 release_task 的事，它同时清认领）；
# - 终态 done/cancelled 不在表里——进了终态就出不来，
#   不许 done 改回 open 把干完的活「复活」。
STATUS_TRANSITIONS = {
    "open": ("in_progress", "blocked", "done", "cancelled"),
    "claimed": ("in_progress", "blocked", "done", "cancelled"),
    "in_progress": ("blocked", "done", "cancelled"),
    "blocked": ("in_progress", "done", "cancelled"),
}

# 认领默认有效期：30 分钟。干长活自己续（再 claim 一次就是续期）。
DEFAULT_CLAIM_TTL_SECONDS = 1800


def new_ticket_id():
    """生成一个工单编号（ticket_ + 随机 16 位十六进制）。"""
    return "ticket_" + uuid.uuid4().hex[:16]


def _now_pair(now=None):
    """返回 (epoch 秒, ISO 时间)。now 传 epoch 秒可注入（测试用）。"""
    if now is None:
        moment = datetime.now(timezone.utc)
        return moment.timestamp(), moment.isoformat(timespec="seconds")
    moment = datetime.fromtimestamp(float(now), tz=timezone.utc)
    return float(now), moment.isoformat(timespec="seconds")


def _validate_why(why):
    """校验 why：必须是带 goal_ref（目标引用）和 reason（理由）
    的字典，两样都不能为空——没有「为什么」的工单不许建。"""
    if not isinstance(why, dict):
        raise ValueError(
            "工单必须带 why（为什么干这活）：{goal_ref: 目标引用, reason: 理由}。"
        )
    goal_ref = (why.get("goal_ref") or "").strip()
    reason = (why.get("reason") or "").strip()
    if not goal_ref:
        raise ValueError("why.goal_ref 是空的：这活挂在哪个目标下面，得写清。")
    if not reason:
        raise ValueError("why.reason 是空的：为什么干这活，得写清。")
    return {"goal_ref": goal_ref, "reason": reason}


class TicketStore:
    """工单存储：JSON 文件＋进程内共享锁＋跨进程锁＋原子写。

    file_path 不传时用仓库 tasks/tickets.json（本地运行数据，
    .gitignore 已忽略，不上传）。"""

    def __init__(self, file_path=None):
        if file_path is None:
            file_path = os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                "tasks",
                "tickets.json",
            )
        self.file_path = os.path.abspath(file_path)
        self._lock = _lock_for(self.file_path)
        self._lock_path = self.file_path + ".lock"

    # ---------- 读写底盘（与 task_store 同口径） ----------

    def _read_all(self):
        """读出全部工单（字典：id -> 工单）。文件不存在返回空字典；
        损坏直接报错，不猜、不清空。"""
        if not os.path.exists(self.file_path):
            return {}
        try:
            with open(self.file_path, "r", encoding="utf-8") as handle:
                import json

                data = json.load(handle)
        except (ValueError, OSError) as exc:
            raise RuntimeError(
                f"工单文件损坏，读不出来：{self.file_path}（{exc}）"
            ) from exc
        if not isinstance(data, dict):
            raise RuntimeError(f"工单文件损坏，顶层不是对象：{self.file_path}")
        return data

    def _write_all(self, data):
        """原子写回：唯一临时文件＋带重试的 os.replace。"""
        import json

        directory = os.path.dirname(self.file_path) or "."
        os.makedirs(directory, exist_ok=True)
        fd, tmp_path = tempfile.mkstemp(
            prefix=os.path.basename(self.file_path) + ".tmp.",
            dir=directory,
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(data, handle, ensure_ascii=False, indent=2)
            _replace_with_retry(tmp_path, self.file_path)
        except BaseException:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            raise

    def _mutate(self, fn):
        """在进程内锁＋跨进程锁里「读盘→fn 改→（有改动才）写回」。
        fn(data) 返回 (result, changed)：changed 为 False 时不写盘
        （认领失败这种只读结论不许无谓改文件）。"""
        with self._lock, _cross_process_lock(self._lock_path):
            data = self._read_all()
            result, changed = fn(data)
            if changed:
                self._write_all(data)
            return result

    @staticmethod
    def _history(ticket, kind, actor, detail, at_iso):
        ticket.setdefault("history", []).append(
            {"at": at_iso, "kind": kind, "actor": actor or "", "detail": detail}
        )

    # ---------- 建单 / 查单 ----------

    def create(self, title, why, plan=None, assignee=None, actor=None):
        """建一张工单。title 和 why（goal_ref＋reason）必填，
        缺一样抛 ValueError。返回建好的工单记录。"""
        title = (title or "").strip()
        if not title:
            raise ValueError("工单标题是空的。")
        why = _validate_why(why)
        _, now_iso = _now_pair()
        ticket = {
            "id": new_ticket_id(),
            "title": title,
            "why": why,
            "status": "open",
            "assignee": assignee or None,
            "plan": plan or "",
            "blockers": [],
            "claim": None,
            "history": [],
            "created_at": now_iso,
            "updated_at": now_iso,
        }
        self._history(ticket, "created", actor, f"建单：{title}", now_iso)

        def _add(data):
            data[ticket["id"]] = ticket
            return dict(ticket), True

        return self._mutate(_add)

    def get(self, ticket_id):
        """按 id 取一张工单，没有返回 None。返回副本。"""
        with self._lock:
            ticket = self._read_all().get(ticket_id)
            return dict(ticket) if ticket is not None else None

    def list(self, status=None, assignee=None):
        """列工单，可按状态/负责人过滤，按创建时间排序。"""
        with self._lock:
            tickets = [dict(t) for t in self._read_all().values()]
        if status is not None:
            tickets = [t for t in tickets if t.get("status") == status]
        if assignee is not None:
            tickets = [t for t in tickets if t.get("assignee") == assignee]
        tickets.sort(key=lambda t: t.get("created_at", ""))
        return tickets

    # ---------- 状态 / 备注 ----------

    def update_status(self, ticket_id, status, actor=None, note=None):
        """改工单状态。三道关：
        - status 必须是 6 种之一；claimed 不许直接设（必须走
          claim_task 认领，锁才有意义）；
        - 转移必须在 STATUS_TRANSITIONS 表里：终态 done/cancelled
          不许再转出，六态不许任意乱跳；
        - 工单有未过期认领时，只有认领人（actor==认领的
          worker_id）能改它的状态，非认领人抛 ValueError——
          不然认领锁形同虚设（别人顺手标个 done 就把活关了）。
          actor=None 一律拒绝：工具层 actor 是可选参数、缺省
          就是 None，None 若也放行，等于默认路径绕过认领锁
          （外部评审 letter38 F1）。没有认领、或认领已过期时，
          actor=None 仍可改状态（系统流转不受影响）；转移表
          对所有人照样管（终态对谁都不可逆）。
        done/cancelled 时认领自动释放（history 留痕）。返回改好
        的工单；工单不存在抛 ValueError。"""
        if status not in TICKET_STATUSES:
            raise ValueError(f"工单状态只认 {TICKET_STATUSES}，不是 {status!r}。")
        if status == "claimed":
            raise ValueError("claimed 状态不许直接设，用 claim_task 认领。")
        now_epoch, now_iso = _now_pair()

        def _apply(data):
            ticket = data.get(ticket_id)
            if ticket is None:
                raise ValueError(f"没有这张工单：{ticket_id}")
            old = ticket.get("status")
            if status not in STATUS_TRANSITIONS.get(old, ()):
                raise ValueError(
                    f"工单状态不许从 {old} 直接转到 {status}"
                    "（终态 done/cancelled 不可逆，其余按转移表走）。"
                )
            claim = ticket.get("claim")
            if (
                claim
                and not self._claim_expired(ticket, now_epoch)
                and actor != claim.get("worker_id")
            ):
                holder = claim.get("worker_id")
                if actor is None:
                    raise ValueError(
                        f"这张单正被 {holder} 认领，改状态必须带 actor"
                        "且必须是认领人本人：不带 actor 的调用不许"
                        "动认领中的单。"
                    )
                raise ValueError(
                    f"这张单正被 {holder} 认领，"
                    f"{actor} 不能改它的状态（认领没过期，先等人家干完或释放）。"
                )
            ticket["status"] = status
            ticket["updated_at"] = now_iso
            detail = f"状态 {old} → {status}"
            if note:
                detail += f"：{note}"
            self._history(ticket, "status", actor, detail, now_iso)
            if status in TERMINAL_STATUSES and ticket.get("claim"):
                holder = ticket["claim"].get("worker_id")
                ticket["claim"] = None
                self._history(
                    ticket, "claim_auto_release", actor,
                    f"工单进终态 {status}，{holder} 的认领自动释放。", now_iso,
                )
            return dict(ticket), True

        return self._mutate(_apply)

    def add_note(self, ticket_id, note, actor=None):
        """给工单加一条备注（进 history，kind=note）。返回工单；
        工单不存在或备注为空抛 ValueError。"""
        note = (note or "").strip()
        if not note:
            raise ValueError("备注是空的。")
        _, now_iso = _now_pair()

        def _apply(data):
            ticket = data.get(ticket_id)
            if ticket is None:
                raise ValueError(f"没有这张工单：{ticket_id}")
            ticket["updated_at"] = now_iso
            self._history(ticket, "note", actor, note, now_iso)
            return dict(ticket), True

        return self._mutate(_apply)

    def set_blockers(self, ticket_id, blockers, actor=None):
        """更新卡点列表（字符串列表）。返回工单。"""
        if not isinstance(blockers, list) or not all(
            isinstance(b, str) for b in blockers
        ):
            raise ValueError("blockers 必须是字符串列表。")
        _, now_iso = _now_pair()

        def _apply(data):
            ticket = data.get(ticket_id)
            if ticket is None:
                raise ValueError(f"没有这张工单：{ticket_id}")
            ticket["blockers"] = list(blockers)
            ticket["updated_at"] = now_iso
            self._history(
                ticket, "blockers", actor,
                f"卡点更新：{list(blockers) or '（清空）'}", now_iso,
            )
            return dict(ticket), True

        return self._mutate(_apply)

    # ---------- 认领锁 ----------

    @staticmethod
    def _claim_expired(ticket, now_epoch):
        claim = ticket.get("claim")
        if not claim:
            return False
        try:
            return float(now_epoch) >= float(claim.get("expires_epoch", 0))
        except (TypeError, ValueError):
            return True  # 过期时间坏了：当过期处理，别把单锁死

    def claim_task(self, ticket_id, worker_id, ttl_seconds=None, now=None):
        """原子认领一张工单。

        成功条件：没人认领、认领已过期（接管，history 留痕）、
        或已是本人认领（续期）。被别人有效占着 → 失败，返回
        占用者信息。终态工单不可认领。
        返回 {"ok": bool, "ticket": 工单或 None,
              "holder": 当前占用者（失败时）, "claim_expires_at": ...,
              "reason": 失败原因（成功时为空）}。
        整个判断＋落盘在同一把锁里，两个 worker 同时抢只有
        一个能成功。"""
        worker_id = (worker_id or "").strip()
        if not worker_id:
            raise ValueError("认领必须带 worker_id（谁在认领）。")
        ttl = DEFAULT_CLAIM_TTL_SECONDS if ttl_seconds is None else float(ttl_seconds)
        if ttl <= 0:
            raise ValueError("认领 TTL 必须是正数秒。")
        now_epoch, now_iso = _now_pair(now)
        expires_epoch, expires_iso = _now_pair(now_epoch + ttl)

        def _apply(data):
            ticket = data.get(ticket_id)
            if ticket is None:
                return {
                    "ok": False, "ticket": None, "holder": None,
                    "claim_expires_at": None,
                    "reason": f"没有这张工单：{ticket_id}",
                }, False
            if ticket.get("status") in TERMINAL_STATUSES:
                return {
                    "ok": False, "ticket": dict(ticket), "holder": None,
                    "claim_expires_at": None,
                    "reason": f"工单已是终态 {ticket.get('status')}，不能认领。",
                }, False
            claim = ticket.get("claim")
            previous_holder = claim.get("worker_id") if claim else None
            expired = self._claim_expired(ticket, now_epoch)
            if claim and not expired and previous_holder != worker_id:
                return {
                    "ok": False, "ticket": dict(ticket),
                    "holder": previous_holder,
                    "claim_expires_at": claim.get("expires_at"),
                    "reason": (
                        f"这张单已被 {previous_holder} 认领，"
                        f"{claim.get('expires_at')} 到期后才能接管。"
                    ),
                }, False
            ticket["claim"] = {
                "worker_id": worker_id,
                "claimed_at": now_iso,
                "expires_at": expires_iso,
                "expires_epoch": expires_epoch,
            }
            ticket["assignee"] = worker_id
            ticket["updated_at"] = now_iso
            if claim and expired and previous_holder != worker_id:
                self._history(
                    ticket, "claim_takeover", worker_id,
                    f"原认领人 {previous_holder} 的认领已过期，"
                    f"{worker_id} 接管。", now_iso,
                )
                kind_detail = "接管认领"
            elif claim and previous_holder == worker_id:
                self._history(
                    ticket, "claim", worker_id,
                    f"{worker_id} 续期认领，到期 {expires_iso}。", now_iso,
                )
                kind_detail = "续期"
            else:
                self._history(
                    ticket, "claim", worker_id,
                    f"{worker_id} 认领，到期 {expires_iso}。", now_iso,
                )
                kind_detail = "认领"
            if ticket.get("status") == "open":
                ticket["status"] = "claimed"
            return {
                "ok": True, "ticket": dict(ticket), "holder": worker_id,
                "claim_expires_at": expires_iso,
                "reason": "", "action": kind_detail,
            }, True

        return self._mutate(_apply)

    def release_task(self, ticket_id, worker_id, now=None):
        """释放认领。只有认领本人能释放；认领已过期的，任何人
        都能释放（清掉僵尸锁）。释放后 status 若是 claimed 回
        open。返回同 claim_task 的结果字典。"""
        worker_id = (worker_id or "").strip()
        if not worker_id:
            raise ValueError("释放必须带 worker_id。")
        now_epoch, now_iso = _now_pair(now)

        def _apply(data):
            ticket = data.get(ticket_id)
            if ticket is None:
                return {
                    "ok": False, "ticket": None, "holder": None,
                    "claim_expires_at": None,
                    "reason": f"没有这张工单：{ticket_id}",
                }, False
            claim = ticket.get("claim")
            if not claim:
                return {
                    "ok": False, "ticket": dict(ticket), "holder": None,
                    "claim_expires_at": None,
                    "reason": "这张单现在没人认领，不用释放。",
                }, False
            holder = claim.get("worker_id")
            expired = self._claim_expired(ticket, now_epoch)
            if holder != worker_id and not expired:
                return {
                    "ok": False, "ticket": dict(ticket), "holder": holder,
                    "claim_expires_at": claim.get("expires_at"),
                    "reason": f"认领是 {holder} 的，{worker_id} 不能替别人释放。",
                }, False
            ticket["claim"] = None
            ticket["updated_at"] = now_iso
            if ticket.get("status") == "claimed":
                ticket["status"] = "open"
            self._history(
                ticket, "release", worker_id,
                f"{worker_id} 释放了 {holder} 的认领"
                + ("（认领已过期，清僵尸锁）" if holder != worker_id else "")
                + "。", now_iso,
            )
            return {
                "ok": True, "ticket": dict(ticket), "holder": None,
                "claim_expires_at": None, "reason": "",
            }, True

        return self._mutate(_apply)
