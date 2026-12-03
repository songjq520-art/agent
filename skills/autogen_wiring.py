# skills/autogen_wiring.py（技能生成器接线：经历从哪来、什么时候跑）
# 作用：把 skills/autogen.py 的生成器本体接进十二主流程——本体只
# 管「一份信号怎么变成草稿」，这件管两头：
#   1. 信号来源：现行任务记录（tasks/task_store.py 的 TaskStore，
#      工具循环每跑完一轮干活就落一条，状态 COMPLETED/FAILED、
#      tool_calls 记了调过哪些工具、各自成没成）。终态任务里真
#      动过工具的，转成生成器吃的经历记录（collect_signals 的
#      输入形状）。只转元数据：工具名序列（签名＋步骤）、任务号
#      （来源 id）、成败、时间——任务目标原文、工具参数、工具
#      结果一概不进经历记录（那些是正文/隐私面，生成技能只需要
#      「哪套做法、成没成」）。
#   2. 触发节奏：AutogenBatchRunner.run_batch 跑一批——读任务
#      记录→聚簇（同签名成功 ≥ min_occurrences 才成信号）→逐份
#      生成。挂进 web/server.py 的记忆维护调度当一项每日任务
#      （make_maintenance_runner 产出无参可调用对象，注入套路与
#      影子观察那项一致），不另起轮询。同一信号内容没变（签名＋
#      成功次数＋来源 id 集合的指纹相同）就跳过，不每天重跑考题
#      重写草稿；经验涨了（成功次数变多）指纹才变、才再生成。
#
# 红线（与生成器本体的口径一致，都有测试钉住）：
#   - 对记忆只读：本模块只读 TaskStore（它自己的任务文件），
#     不碰记忆账本、不碰活记忆；经历不新造文件，任务记录就是
#     现行干活记录。
#   - 草稿只进待转正队列，绝不自动转正：批跑只调 generate 与
#     补考（examine_pending_drafts），approve/reject 是人工入口，
#     本模块没有任何调用路径。
#   - 考题执行器仍是注入的：生产由 web/server 注入模型考官
#     （skills/exam_executor，DeepSeek 满血＋flash 兜底，走判官
#     同一条模型通路记账）；没注入时草稿照常落区、状态如实记
#     draft 与原因，不许假考。演示/测试注入确定性执行器即可验
#     全链（含入队）。
#   - 存量待考草稿靠补考开考：信号指纹没变的草稿不会再走
#     generate，批跑末尾统一补考从没真正考过的（examine 为空）
#     草稿——工具流程类由考官侧按步骤合成固定考题；真考过没过
#     的不重复考，考官不可用时保持待考、下一批再来。
#   - 提炼器默认仍是生成器本体的确定性模板（不调模型、零花费）。

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path

from skills.autogen import SkillAutogen, collect_signals, default_drafts_root

ACTOR = "skill-autogen-wiring"
WIRING_STATE_FILENAME = "autogen_wiring_state.json"

_TERMINAL = ("COMPLETED", "FAILED")
_EXECUTED_STATUSES = ("ok", "failed", "timeout")


def task_to_experience_record(task):
    """一条任务记录 → 一条经历记录（纯元数据）；不是干活经历返回 None。

    认账口径：任务到了终态（COMPLETED/FAILED）且真执行过工具
    （tool_calls 里有 ok/failed/timeout 的记录）才算一回「干活」；
    纯聊天任务（没动工具）不是成套做法，不转。签名是工具名按
    执行顺序拼成的序列——同一套做法下次还走同一串工具，签名
    就对得上。任务目标原文（BOOS 的原话）和工具参数/结果绝不
    进记录：来源链只留 task_id，回溯去任务文件里查。
    """
    if not isinstance(task, dict):
        return None
    status = task.get("status")
    if status not in _TERMINAL:
        return None
    calls = [
        call
        for call in (task.get("tool_calls") or [])
        if isinstance(call, dict) and call.get("status") in _EXECUTED_STATUSES
    ]
    if not calls:
        return None
    tools = [str(call.get("tool") or "") for call in calls]
    if any(not tool for tool in tools):
        return None
    signature = ">".join(tools)
    return {
        "id": str(task.get("task_id") or ""),
        "signature": signature,
        "outcome": "success" if status == "COMPLETED" else "failure",
        "title": "工具流程：" + " → ".join(tools),
        "steps": [f"调用工具 {tool}" for tool in tools],
        "summary": "",
        "suggested_name": "",
        "example_cases": [],
        "actor": "agent-loop",
        "recorded_at": str(task.get("updated_at") or task.get("created_at") or ""),
    }


def records_from_task_store(task_store):
    """从任务存储读全部终态任务，转成经历记录（按时间、编号排序）。

    只用 TaskStore 的公开读口（list_by_status），只读不写。
    排序是为了 collect_signals 里「最后一条成功记录」的口径
    稳定：同签名的原料按任务完成时间排，最新的一份当提炼原料。
    """
    records = []
    for status in _TERMINAL:
        for task in task_store.list_by_status(status):
            record = task_to_experience_record(task)
            if record is not None:
                records.append(record)
    records.sort(key=lambda r: (r["recorded_at"], r["id"]))
    return records


def _signal_fingerprint(signal):
    """信号内容指纹：签名＋成功次数＋来源 id 集合。

    三样都没变＝这簇经验没长过，草稿不用重生成；成功次数涨了
    或来源添了新记录，指纹就变，下一批会再生成（草稿随经验
    更新，走生成器自己的受控改写路径）。
    """
    payload = "\n".join(
        [signal.signature, str(signal.occurrences)]
        + sorted(signal.source_ids)
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


class AutogenBatchRunner:
    """技能生成批跑器：读经历→聚簇→逐份生成，产一批摘要。

    drafts_root：草稿区（与生成器本体、manage.py skills 同一处）。
    records_provider：无参可调用对象，返回经历记录列表；不传就
        从 TaskStore 现行任务记录转（生产口径）。
    exam_executor / distiller / protected_names：原样透传给
        SkillAutogen（执行器不传＝草稿只落区待考，诚实降级）。
    state_path：指纹状态文件，不传放草稿区里的
        autogen_wiring_state.json（生成器自己的数据面，不进
        记忆目录、不进账本）。
    """

    def __init__(
        self,
        drafts_root,
        *,
        records_provider=None,
        exam_executor=None,
        distiller=None,
        protected_names=(),
        min_occurrences=3,
        state_path=None,
    ):
        self.drafts_root = Path(drafts_root)
        self._records_provider = records_provider
        self._exam_executor = exam_executor
        self._autogen = SkillAutogen(
            self.drafts_root,
            protected_names=protected_names,
            distiller=distiller,
            exam_executor=exam_executor,
        )
        self._min_occurrences = int(min_occurrences)
        self._state_path = (
            Path(state_path)
            if state_path
            else self.drafts_root / WIRING_STATE_FILENAME
        )

    # ---------- 指纹状态（批跑器自己的小账） ----------

    def _load_state(self) -> dict:
        try:
            data = json.loads(self._state_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _save_state(self, state: dict) -> None:
        self._state_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_path = tempfile.mkstemp(
            prefix=self._state_path.name + ".tmp.",
            dir=str(self._state_path.parent),
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(state, handle, ensure_ascii=False, indent=2)
            os.replace(tmp_path, self._state_path)
        except BaseException:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            raise

    # ---------- 批跑 ----------

    def _read_records(self):
        if self._records_provider is not None:
            return list(self._records_provider() or [])
        from tasks.task_store import TaskStore

        return records_from_task_store(TaskStore())

    def run_batch(self) -> dict:
        """跑一批：到期信号逐份生成，返回摘要（维护调度记状态/日志）。

        单份信号生成失败不带崩整批（generate 本身不抛，这里再
        兜一层）；指纹没变的信号跳过并计数。提炼器出错的那种
        拒绝不记指纹——下一批还会重试，不许把一次偶发失败钉
        成永久跳过。
        """
        records = self._read_records()
        signals = collect_signals(
            records, min_occurrences=self._min_occurrences
        )
        state = self._load_state()
        fingerprints = state.setdefault("fingerprints", {})
        counts = {
            "generated": 0,
            "pending_approval": 0,
            "draft": 0,
            "exam_failed": 0,
            "rejected": 0,
            "skipped_unchanged": 0,
        }
        results = []
        for signal in signals:
            fingerprint = _signal_fingerprint(signal)
            if fingerprints.get(signal.signature) == fingerprint:
                counts["skipped_unchanged"] += 1
                continue
            try:
                result = self._autogen.generate(signal)
            except Exception as exc:  # noqa: BLE001 - 单份崩不带崩整批
                result = None
                results.append(
                    {"signature": signal.signature, "status": "error",
                     "name": "", "reason": f"生成抛错：{exc}"}
                )
                counts["rejected"] += 1
            if result is not None:
                results.append(
                    {"signature": signal.signature, "status": result.status,
                     "name": result.name, "reason": result.reason}
                )
                counts["generated"] += 1
                if result.status in counts:
                    counts[result.status] += 1
                else:
                    counts["rejected"] += 1
                transient = result.status == "rejected" and str(
                    result.reason
                ).startswith("提炼器出错")
                if not transient:
                    fingerprints[signal.signature] = fingerprint
        # 补考：存量待考草稿（指纹没变、不会再走 generate 的）
        # 里从没真正考过的，逐份开考。没配执行器时不开考（草稿
        # 保持待考，与 generate 的诚实降级同口径）；补考整体崩
        # 了不带崩整批，下一批再来。
        examined = 0
        if self._exam_executor is not None:
            try:
                exam_results = self._autogen.examine_pending_drafts()
            except Exception:  # noqa: BLE001 - 补考崩不带崩整批
                exam_results = []
            for result in exam_results:
                examined += 1
                results.append(
                    {"signature": "", "status": result.status,
                     "name": result.name, "reason": result.reason,
                     "via": "examine"}
                )
                if result.status in counts:
                    counts[result.status] += 1
                else:
                    counts["rejected"] += 1
        self._save_state(state)
        return {
            "status": "ok",
            "records": len(records),
            "signals": len(signals),
            "examined": examined,
            **counts,
            "results": results,
        }


def make_maintenance_runner(drafts_root=None, **kwargs):
    """产出维护调度要的无参 runner：跑一批技能生成，返回摘要。

    草稿区默认与 manage.py skills 同一处（仓库根 skill_drafts/），
    管理命令查得到批跑产物。其余参数（exam_executor 等）原样
    透传给 AutogenBatchRunner——生产由 web/server 传模型考官
    执行器（见文件头），不传就是没配考官的诚实降级。
    """
    runner = AutogenBatchRunner(
        Path(drafts_root) if drafts_root else default_drafts_root(),
        **kwargs,
    )
    return runner.run_batch
