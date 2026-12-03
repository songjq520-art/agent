# skills/evals.py（技能考题集：Paperclip 借鉴①，2026-12-02）
# 作用：给每个技能配一份固定考题（技能目录里的 evals.json），
#   技能改完先跑一遍题、成绩单存档，转正前查最近一次成绩单——
#   没成绩单、没全过、或技能内容在考完后又改过（成绩单过期），
#   都不许转正。BOOS 点头时看的是成绩单，不是光听汇报。
#
# 形态：
#   - 考题文件跟技能目录走：<技能目录>/evals.json，格式见
#     load_exam 的文档；检查器四种：contains（输出必须包含）、
#     not_contains（必须不包含）、tool_called（必须调用某工具）、
#     json_structure（输出须是 JSON 且带齐指定键/字段值对得上）。
#   - runner 不认识模型：执行函数由调用方注入
#     executor(用例输入) -> 结果。结果可以是字符串（纯文本输出），
#     或字典 {"text": 文本, "tool_calls": [工具名, ...]}（也可以用
#     "output" 代替 "text"）。这样测试里用替身执行器就能端到端跑，
#     以后接真 Agent 循环时换注入即可，本模块不用改。
#   - 成绩单落盘存档：默认放仓库 memory/skill_evals/（跟记忆数据
#     同一约定、本地不上传），一份运行一个 JSON 文件，和主账本
#     分开——考题成绩是验收材料，不是记忆事件，不灌账本。
#   - 转正检查只出函数（check_promotion_readiness）：本块不改
#     memory/skills.py 的 promote 调用方，接线等后续拍板。

import copy
import hashlib
import json
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path

EXAM_FILENAME = "evals.json"
_CHECKER_TYPES = ("contains", "not_contains", "tool_called", "json_structure")


def _now_iso():
    # 微秒精度：同秒连跑两次时 ran_at 也分得出先后（letter40 #3：
    # 秒精度下同秒两份成绩单谁新谁旧只能靠文件枚举顺序，不可靠）。
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def default_archive_dir():
    """成绩单默认存档目录：仓库 memory/skill_evals/。"""
    return Path(__file__).resolve().parent.parent / "memory" / "skill_evals"


def skill_content_hash(skill_dir):
    """技能内容哈希：SKILL.md 全文＋evals.json 全文一起 sha256。
    成绩单记下它，转正检查时和当前内容比对——考完又改过技能
    正文、或把考题本身换了/改了，成绩单都作废（以前只哈希
    SKILL.md，考后换题旧成绩单照样有效，是个洞）。
    口径：evals.json 不存在时以固定标记代替其内容参与哈希——
    「没有考题文件」本身是一个状态，之后补上 evals.json 哈希
    必然变化、旧成绩单失效（往安全方向失效）。"""
    skill_dir = Path(skill_dir)
    digest = hashlib.sha256()
    digest.update((skill_dir / "SKILL.md").read_bytes())
    digest.update(b"\n---evals.json---\n")
    exam_path = skill_dir / EXAM_FILENAME
    if exam_path.exists():
        digest.update(exam_path.read_bytes())
    else:
        digest.update(b"<missing>")
    return digest.hexdigest()


def exam_content_hash(exam):
    """实际用的那份考题的内容哈希：exam 字典规范化 JSON
    （json.dumps(exam, sort_keys=True, ensure_ascii=False)）的
    sha256。成绩单记下它（字段 exam_hash），转正检查时从技能
    目录 load_exam 加载当前考题、算同样的哈希比对——保证
    「考的题」和「转正时绑的题」是同一份（贵妃 letter38 F2：
    以前成绩单只记磁盘文件哈希，exam= 直传另一份题跑出来的
    成绩单照样盖磁盘题的哈希，考的和绑的不是一份）。"""
    canonical = json.dumps(exam, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


# ---------- 考题加载 ----------

def load_exam(skill_dir):
    """读技能目录里的 evals.json 并校验形状，返回考题字典。

    格式：
      {
        "skill": "<技能名，应与目录名一致>",
        "version": 1,
        "cases": [
          {"id": "用例编号", "input": "给执行函数的输入",
           "checks": [
             {"type": "contains", "text": "必须出现的片段"},
             {"type": "not_contains", "text": "不许出现的片段"},
             {"type": "tool_called", "tool": "工具名"},
             {"type": "json_structure",
              "keys": ["必须有的键", ...],
              "fields": {"键": "期望值"}}   # keys/fields 至少给一个
           ]}
        ]
      }
    形状不对直接抛 ValueError，错在哪说清，不许带病跑题。"""
    skill_dir = Path(skill_dir)
    exam_path = skill_dir / EXAM_FILENAME
    if not exam_path.exists():
        raise ValueError(f"这个技能没有考题文件：{exam_path}")
    try:
        exam = json.loads(exam_path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise ValueError(f"考题文件不是合法 JSON：{exam_path}（{exc}）") from exc
    return _validate_exam(exam, skill_dir)


def _validate_exam(exam, skill_dir):
    """校验考题字典的形状，返回原字典。load_exam（读文件）和
    run_skill_evals 的 exam= 直传参数共用这一套校验——直传不许
    绕过校验开后门（空 checks、重复 id 这类带病考题从哪条路
    进来都拦）。skill 字段写了就必须与技能目录名一致：成绩单
    按目录名存档、转正按目录名查，名字对不上会永远查不到
    成绩单、把正常转正卡死，所以加载时就报错明说。"""
    skill_dir = Path(skill_dir)
    if not isinstance(exam, dict):
        raise ValueError("考题顶层必须是对象。")
    skill_field = exam.get("skill")
    if skill_field is not None and skill_field != skill_dir.name:
        raise ValueError(
            f"考题里的 skill 是 {skill_field!r}，和技能目录名 "
            f"{skill_dir.name!r} 对不上：成绩单按目录名存档/查询，"
            "名字不一致会永远查不到成绩单。把 skill 改成目录名。"
        )
    cases = exam.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError("考题 cases 必须是非空列表。")
    seen_ids = set()
    for case in cases:
        if not isinstance(case, dict) or not case.get("id"):
            raise ValueError(f"考题用例必须带 id：{case!r}")
        if case["id"] in seen_ids:
            raise ValueError(f"考题用例 id 重复：{case['id']}")
        seen_ids.add(case["id"])
        if "input" not in case:
            raise ValueError(f"考题用例 {case['id']} 缺 input。")
        checks = case.get("checks")
        if not isinstance(checks, list) or not checks:
            raise ValueError(f"考题用例 {case['id']} 的 checks 必须是非空列表。")
        for check in checks:
            _validate_check(case["id"], check)
    return exam


def _validate_check(case_id, check):
    if not isinstance(check, dict):
        raise ValueError(f"用例 {case_id} 的检查器必须是对象：{check!r}")
    ctype = check.get("type")
    if ctype not in _CHECKER_TYPES:
        raise ValueError(
            f"用例 {case_id} 的检查器类型只认 {_CHECKER_TYPES}，不是 {ctype!r}。"
        )
    if ctype in ("contains", "not_contains") and not check.get("text"):
        raise ValueError(f"用例 {case_id} 的 {ctype} 检查器必须带 text。")
    if ctype == "tool_called" and not check.get("tool"):
        raise ValueError(f"用例 {case_id} 的 tool_called 检查器必须带 tool。")
    if ctype == "json_structure" and not check.get("keys") and not check.get("fields"):
        raise ValueError(
            f"用例 {case_id} 的 json_structure 检查器必须带 keys 或 fields。"
        )


# ---------- 判分 ----------

def _normalize_result(result):
    """把执行函数的返回值归一成 (文本, 工具名列表)。
    字符串 → 文本就是它、无工具记录；字典 → 文本取 text/output
    （都没有就把整个字典 JSON 化），工具名取 tool_calls。"""
    if isinstance(result, str):
        return result, []
    if isinstance(result, dict):
        text = result.get("text")
        if text is None:
            text = result.get("output")
        if text is None:
            text = json.dumps(result, ensure_ascii=False, default=str)
        calls = result.get("tool_calls") or []
        names = [
            c.get("name") if isinstance(c, dict) else str(c) for c in calls
        ]
        return str(text), names
    return str(result), []


def _run_check(check, text, tool_names):
    """跑一条检查器，返回 {"type", "expected", "passed", "detail"}。"""
    ctype = check["type"]
    if ctype == "contains":
        passed = check["text"] in text
        return {
            "type": ctype, "expected": check["text"], "passed": passed,
            "detail": "" if passed else "输出里没有这段文字。",
        }
    if ctype == "not_contains":
        passed = check["text"] not in text
        return {
            "type": ctype, "expected": check["text"], "passed": passed,
            "detail": "" if passed else "输出里出现了不许出现的文字。",
        }
    if ctype == "tool_called":
        passed = check["tool"] in tool_names
        return {
            "type": ctype, "expected": check["tool"], "passed": passed,
            "detail": "" if passed else f"实际调用的工具：{tool_names or '（无）'}。",
        }
    # json_structure
    expected = {"keys": check.get("keys") or [], "fields": check.get("fields") or {}}
    try:
        parsed = json.loads(text)
    except ValueError:
        return {
            "type": ctype, "expected": expected, "passed": False,
            "detail": "输出不是合法 JSON。",
        }
    if not isinstance(parsed, dict):
        return {
            "type": ctype, "expected": expected, "passed": False,
            "detail": "输出是 JSON 但顶层不是对象。",
        }
    missing = [k for k in expected["keys"] if k not in parsed]
    # fields 比对必须先看键在不在：parsed.get(k) 把「缺键」和
    # 「键在、值为 null」都算成 None，期望值正好是 None 时缺键
    # 会被误判通过（letter40 #4）。缺键单独记成 <缺失>。
    wrong = {}
    for k, v in expected["fields"].items():
        if k not in parsed:
            wrong[k] = ("<缺失>", v)
        elif parsed[k] != v:
            wrong[k] = (parsed[k], v)
    passed = not missing and not wrong
    detail = ""
    if missing:
        detail += f"缺键：{missing}。"
    if wrong:
        detail += f"字段值对不上（实际, 期望）：{wrong}。"
    return {"type": ctype, "expected": expected, "passed": passed, "detail": detail}


def run_skill_evals(skill_dir, executor, archive_dir=None, exam=None):
    """对一个技能跑一遍考题，成绩单落盘存档，返回成绩单字典。

    executor：注入的执行函数，签名 executor(用例输入) -> 结果
    （形状见文件头）。单条用例执行抛异常，只算这条不过，
    原因记进成绩单，不许带崩整轮。
    archive_dir：成绩单存哪，不传用 default_archive_dir()。
    exam：直接传考题字典（测试/调用方已加载时用），不传从
    技能目录读 evals.json。直传的考题同样过 _validate_exam
    全套校验，不许绕过校验（空 checks 之类直接报错）。
    成绩单除 content_hash（磁盘文件哈希）外，还记 exam_hash
    ——实际用的这份 exam 的内容哈希；转正检查拿它和当前
    磁盘考题比对，直传另一份题跑出的成绩单过不了转正。"""
    skill_dir = Path(skill_dir)
    if exam is None:
        exam = load_exam(skill_dir)
    else:
        exam = _validate_exam(exam, skill_dir)
    # 冻结快照（letter39 复验 F2 残留收口）：判分循环和 exam_hash
    # 都只对这份深拷贝。判分中途谁改了外面那份共享 exam 对象
    # （执行函数的回调、调用方手滑），既影响不到实际判的题，
    # 也动不了成绩单的指纹——实考题与转正认的题从此是同一份。
    exam = copy.deepcopy(exam)
    # 成绩单命名统一用目录名（与转正检查的查询口径一致；
    # exam.skill 只作一致性校验，不拿来命名）。
    skill_name = skill_dir.name
    content_hash = skill_content_hash(skill_dir)
    case_results = []
    for case in exam["cases"]:
        try:
            raw = executor(case["input"])
            text, tool_names = _normalize_result(raw)
            checks = [_run_check(c, text, tool_names) for c in case["checks"]]
            error = None
        except Exception as exc:  # noqa: BLE001 - 单条崩不许带崩整轮
            checks = []
            error = f"执行函数出错：{exc}"
        case_results.append({
            "id": case["id"],
            "passed": error is None and bool(checks)
                      and all(c["passed"] for c in checks),
            "checks": checks,
            "error": error,
        })
    passed_count = sum(1 for c in case_results if c["passed"])
    report = {
        "skill": skill_name,
        "skill_dir": str(skill_dir),
        "content_hash": content_hash,
        "exam_hash": exam_content_hash(exam),
        "exam_version": exam.get("version"),
        "ran_at": _now_iso(),
        "total": len(case_results),
        "passed": passed_count,
        "all_passed": passed_count == len(case_results),
        "cases": case_results,
    }
    _archive_report(report, Path(archive_dir) if archive_dir else default_archive_dir())
    return report


def _archive_report(report, archive_dir):
    """成绩单落盘：一个运行一个文件（原子写，写一半断电不留
    半个文件）。文件名带技能名和时间戳，同秒撞名加序号。

    文件名直接拼字符串，不许用 Path.with_suffix：技能名带点
    （foo.bar）时 with_suffix 会把第一个点之后连时间戳一起当
    后缀换掉，成绩单写成 foo.json、查询永远找不到；撞名循环
    里再 with_suffix 目标恒不变、直接死循环（letter40 #1）。
    撞名占位用 O_EXCL 独占创建：两个同秒并发运行各占各的名，
    不许先 exists 后 replace、后完成者把先完成者覆盖掉
    （letter40 #2）。占下的空文件随后被 os.replace 换成正文；
    万一进程死在中间，只留一个空文件，查询端按坏文件跳过。"""
    archive_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    base_name = f"{report['skill']}-{stamp}"
    counter = 1
    while True:
        name = (
            f"{base_name}.json" if counter == 1
            else f"{base_name}-{counter}.json"
        )
        target = archive_dir / name
        try:
            claim_fd = os.open(target, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            counter += 1
            continue
        os.close(claim_fd)
        break
    fd, tmp_path = tempfile.mkstemp(
        prefix=target.name + ".tmp.", dir=str(archive_dir)
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(report, handle, ensure_ascii=False, indent=2)
        os.replace(tmp_path, target)
    except BaseException:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        try:
            os.unlink(target)  # 占位是我们独占的，写失败就撤掉
        except OSError:
            pass
        raise
    return target


# ---------- 查成绩单 / 转正检查 ----------

def _archive_seq(path):
    """成绩单文件名里的归档序号：<技能>-<时间戳>.json 是第 1 份，
    <技能>-<时间戳>-N.json 是第 N 份（同秒撞名时按归档先后递增）。
    解析不出按 1 算。"""
    match = re.search(r"-\d{8}T\d{6}(?:-(\d+))?\.json$", path.name)
    if match and match.group(1):
        return int(match.group(1))
    return 1


def latest_report(skill_name, archive_dir=None):
    """某技能最近一次的成绩单，没有返回 None。按 ran_at 比，
    不按文件名猜。坏文件跳过，不许一份坏存档把查询带崩。

    ran_at 不是字符串（缺失、被写成数字等）的存档按坏文件
    跳过——拿它和字符串比大小会直接 TypeError 打崩查询
    （letter40 #5）。ran_at 相等（存量秒精度成绩单同秒两份）
    时按文件名里的归档序号定先后，序号大的更新，不许靠
    glob 枚举顺序碰运气（letter40 #3；新成绩单 ran_at 已是
    微秒精度，正常不会相等）。"""
    archive_dir = Path(archive_dir) if archive_dir else default_archive_dir()
    if not archive_dir.exists():
        return None
    best = None
    best_key = None
    for path in archive_dir.glob(f"{skill_name}-*.json"):
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            continue
        if not isinstance(report, dict) or report.get("skill") != skill_name:
            continue
        ran_at = report.get("ran_at")
        if not isinstance(ran_at, str) or not ran_at:
            continue
        key = (ran_at, _archive_seq(path))
        if best_key is None or key > best_key:
            best = report
            best_key = key
    return best


def check_promotion_readiness(skill_dir, archive_dir=None):
    """转正前检查：这个技能现在够不够格转正（只查考题这一关）。

    返回 {"ok": bool, "reason": str, "report": 成绩单或 None}。
    不许转正的情况，各自说清原因：
    - 没有成绩单（从没跑过考题，或技能目录/SKILL.md 不在）；
    - 成绩单没有 exam_hash（旧成绩单，证明不了当时考的是
      哪份题——安全方向，一律重跑）；
    - 最近一次没全过（带分数）；
    - 技能内容在上次考题后改过（文件哈希对不上，成绩单过期）；
    - 成绩单考的题与当前考题不是一份（exam_hash 对不上：
      当时直传的是另一份题，或考后换了题）。
    本函数只做检查，不改任何转正流程——接线等后续拍板。"""
    skill_dir = Path(skill_dir)
    skill_md = skill_dir / "SKILL.md"
    if not skill_md.exists():
        return {
            "ok": False,
            "reason": f"技能目录里没有 SKILL.md：{skill_dir}",
            "report": None,
        }
    report = latest_report(skill_dir.name, archive_dir=archive_dir)
    if report is None:
        return {
            "ok": False,
            "reason": (
                f"技能 {skill_dir.name} 没有成绩单：先跑一遍考题"
                "（run_skill_evals），全过了再谈转正。"
            ),
            "report": None,
        }
    if not report.get("exam_hash"):
        return {
            "ok": False,
            "reason": (
                f"技能 {skill_dir.name} 的成绩单没有 exam_hash"
                "（旧成绩单），证明不了当时考的就是现在这份题，须重跑考题。"
            ),
            "report": report,
        }
    if report.get("content_hash") != skill_content_hash(skill_dir):
        return {
            "ok": False,
            "reason": (
                f"技能 {skill_dir.name} 的内容在上次考题"
                f"（{report.get('ran_at')}）之后改过，成绩单已过期，须重跑考题。"
            ),
            "report": report,
        }
    try:
        current_exam = load_exam(skill_dir)
    except ValueError as exc:
        return {
            "ok": False,
            "reason": (
                f"技能 {skill_dir.name} 当前考题加载失败（{exc}），"
                "无法核对成绩单考的题，须先修好考题再重跑。"
            ),
            "report": report,
        }
    if report.get("exam_hash") != exam_content_hash(current_exam):
        return {
            "ok": False,
            "reason": (
                f"技能 {skill_dir.name} 的成绩单考的题与当前考题不一致"
                "（当时直传的是另一份题，或考后换了题），"
                "须用当前考题重跑。"
            ),
            "report": report,
        }
    if not report.get("all_passed"):
        return {
            "ok": False,
            "reason": (
                f"技能 {skill_dir.name} 最近一次考题没全过"
                f"（{report.get('passed')}/{report.get('total')}，"
                f"{report.get('ran_at')}），不许转正。"
            ),
            "report": report,
        }
    return {
        "ok": True,
        "reason": (
            f"技能 {skill_dir.name} 最近一次考题全过"
            f"（{report.get('passed')}/{report.get('total')}，"
            f"{report.get('ran_at')}），且内容未再改动。"
        ),
        "report": report,
    }
