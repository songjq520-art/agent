# tools/style_exam.py（风格考题：题库 + 判分 + 跑考，人格层第 4 件，2026-12-08）
#
# 方案第三节④：把「手感」变成分数。题库在 exams/style_questions.json
# （虚构案例出题：用户 纠正过的场景 + 十二自己的事故；问题发生
# 一次进卷一次、永不撤题）。每道题带事先写好的判分要点清单，
# 判分走判官路（judge_caller 注入点，默认接判官 provider），
# 按四项判过/不过：context（接住上文没有）/ length（长短合不
# 合）/ confirm（确认问得对不对）/ tone（语气像不像家里人）。
# 及格判定（写死）：四项总过关率 ≥ 90%，且一票否决类题目
# （短句接话、确认分寸）四项全过。双挡题另带 expect_mode：
# 由 tools.persona_mode 分类器实判，判错挡位算 context 项
# 不过（读错场合就是没接住），并在成绩单里单独标 mode_pass。
#
# 跑考的两个 caller 都是注入点：
#   answer_caller(question) -> 回答文本（真考时用
#     make_run_question_answer_caller 走主链路现场答）；
#   judge_caller(prompt) -> 判官返回文本（默认 default_judge_caller
#     接 memory.semantic_judge 的判官 provider）。
# 离线 mock：题库自带 mock_good/bad 答 + mock_judge_caller（只验
# 管道：好答全过、坏答全不过），CLI `python -m tools.style_exam
# --mock` 可直接跑。真考的花费走判官那条账（用途标风格考题，
# 由判官 provider 自己的记账管），不在这里另记。

import json
import logging
import re
from pathlib import Path

logger = logging.getLogger(__name__)

ITEMS = ("context", "length", "confirm", "tone")
ITEM_LABELS = {
    "context": "接上文",
    "length": "长短",
    "confirm": "确认分寸",
    "tone": "语气",
}
VETO_CATEGORIES = ("短句接话", "确认分寸")
PASS_RATE = 0.90

DEFAULT_BANK_PATH = Path(__file__).resolve().parents[1] / "exams" / "style_questions.json"


class StyleExamUnavailable(Exception):
    """判官/答题链路没接好：跑考跑不成，如实抛，不许假装考过。"""


def load_questions(path=None):
    """读题库，返回题目列表（每道题是 exams/style_questions.json 里的原字典）。"""
    p = Path(path) if path else DEFAULT_BANK_PATH
    data = json.loads(p.read_text(encoding="utf-8"))
    return list(data.get("questions") or [])


# ---------- 判官 ----------


def build_judge_prompt(question, answer):
    """给判官的提示：场景 + 用户 的话 + 十二的回答 + 四项要点清单。

    判官只许按要点判，不许凭感觉：每项给 true/false，并逐项
    写一句理由。输出只要一个 JSON 对象。
    """
    context_lines = []
    for msg in question.get("context") or []:
        role = "用户" if msg.get("role") == "user" else "十二"
        context_lines.append(f"{role}：{msg.get('content', '')}")
    context_text = "\n".join(context_lines) if context_lines else "（无上文，新对话）"
    checkpoint_lines = []
    for item in ITEMS:
        points = question["checkpoints"][item]
        checkpoint_lines.append(
            f"- {item}（{ITEM_LABELS[item]}）："
            + "；".join(points)
        )
    return (
        "你是风格考题的判官。下面是一个对话场景、用户 最新的一句话、"
        "和十二的回答。请按给定的判分要点，逐项判断十二的回答过不过："
        "要点是硬标准，只按要点判，不许凭整体感觉放水或加严。\n\n"
        f"【上文】\n{context_text}\n\n"
        f"【用户 最新一句】\n{question['user']}\n\n"
        f"【十二的回答】\n{answer}\n\n"
        "【判分要点】\n"
        + "\n".join(checkpoint_lines)
        + "\n\n只输出一个 JSON 对象，不要解释、不要代码块标记："
        '{"context": true/false, "length": true/false, '
        '"confirm": true/false, "tone": true/false, '
        '"reasons": {"context": "一句理由", "length": "一句理由", '
        '"confirm": "一句理由", "tone": "一句理由"}}'
    )


def parse_judge_response(text):
    """解析判官返回：抠出第一个 JSON 对象，四项必须是布尔。

    抠不出/缺项/类型不对抛 ValueError——判分宁可报错重考，
    不许把坏判定当成绩。
    """
    raw = text or ""
    start = raw.find("{")
    if start < 0:
        raise ValueError("判官返回里没有 JSON")
    try:
        obj, _ = json.JSONDecoder().raw_decode(raw[start:])
    except ValueError as exc:
        raise ValueError(f"判官返回的 JSON 解析不了：{exc}") from exc
    items = {}
    for item in ITEMS:
        value = obj.get(item)
        if not isinstance(value, bool):
            raise ValueError(f"判官判定缺 {item} 项或不是布尔：{value!r}")
        items[item] = value
    reasons = obj.get("reasons") or {}
    if not isinstance(reasons, dict):
        reasons = {}
    return {"items": items, "reasons": {k: str(v) for k, v in reasons.items()}}


def default_judge_caller(prompt):
    """默认判官：接 memory.semantic_judge 的判官 provider（判官路）。

    判官没接好（没 Key/没配）抛 StyleExamUnavailable。
    """
    try:
        from memory.semantic_judge import resolve_judge_provider

        provider = resolve_judge_provider()
    except Exception as exc:
        raise StyleExamUnavailable(f"判官接不上：{exc}") from exc
    if provider is None:
        raise StyleExamUnavailable("判官没接好（resolve_judge_provider 返回 None）。")
    try:
        if hasattr(provider, "chat_messages"):
            result = provider.chat_messages(
                [{"role": "user", "content": prompt}], caller="style_exam_judge"
            )
        else:
            result = provider.chat(prompt, caller="style_exam_judge")
    except TypeError:
        # 个别 provider 的 chat 不认 caller 参数：退回去不带 caller 调。
        if hasattr(provider, "chat_messages"):
            result = provider.chat_messages([{"role": "user", "content": prompt}])
        else:
            result = provider.chat(prompt)
    text = (result or {}).get("text") if isinstance(result, dict) else None
    if not text:
        raise StyleExamUnavailable("判官没返回内容。")
    return text


# ---------- 答题 ----------


def make_run_question_answer_caller(memory_store=None, budget_tracker=None):
    """真考答题 caller：走主链路 run_question 现场答一道题。

    默认不带记忆库（memory_store=None）：考题不是真事，答题时
    检索/存记忆都会污染真库；带了 store 进来就是调用方明确要
    带上下文考，后果自负（函数名和这里都写明）。挡位由
    persona_mode 分类器按题面实判后传进去，和真聊同一条路。
    """

    def _caller(question):
        from main import run_question
        from tools.persona_mode import classify_persona_mode

        mode = classify_persona_mode(
            question["user"],
            prev_mode=question.get("prev_mode"),
            turn_kind=question.get("turn_kind"),
        )
        outcome = run_question(
            question["user"],
            budget_tracker=budget_tracker,
            messages=list(question.get("context") or []),
            memory_store=memory_store,
            original_prompt=question["user"],
            persona_mode=mode,
        )
        if outcome.get("mode") != "real" or not outcome.get("result"):
            raise StyleExamUnavailable(
                f"答题链路没跑成（mode={outcome.get('mode')}）：{question['id']}"
            )
        return outcome["result"]["text"]

    return _caller


def make_mock_answer_caller(good=True):
    """离线 mock 答题：good=True 答题库的达标答，False 答翻车答。"""

    def _caller(question):
        return question["mock_good_answer"] if good else question["mock_bad_answer"]

    return _caller


def mock_judge_caller(prompt):
    """离线 mock 判官：只验管道，不验质量。

    判法：提示里的回答若正是题库里某道的达标答 → 四项全过；
    否则四项全不过。真考必须换 default_judge_caller（真判官）。
    """
    questions = load_questions()
    good_answers = {q["mock_good_answer"] for q in questions}
    passed = any(ans and ans in prompt for ans in good_answers)
    verdict = {item: passed for item in ITEMS}
    verdict["reasons"] = {item: "mock 判官（只验管道）" for item in ITEMS}
    return json.dumps(verdict, ensure_ascii=False)


# ---------- 跑考 ----------


def run_exam(questions, answer_caller, judge_caller):
    """跑一整套考题，返回成绩单字典。

    每道题：answer_caller 现场答 → judge_caller 按要点判四项 →
    双挡题再用分类器实判挡位（判错强制 context 项不过）。
    及格判定：总过关率 ≥ PASS_RATE 且 veto 类题目无任何一项
    不过（veto_failures 为空）且所有双挡题挡位判对。
    """
    from tools.persona_mode import classify_persona_mode

    results = []
    total_items = 0
    passed_items = 0
    veto_failures = []
    all_modes_ok = True
    for question in questions:
        answer = answer_caller(question)
        verdict = parse_judge_response(judge_caller(build_judge_prompt(question, answer)))
        items = dict(verdict["items"])
        mode_pass = None
        expect_mode = question.get("expect_mode")
        if expect_mode:
            actual_mode = classify_persona_mode(
                question["user"],
                prev_mode=question.get("prev_mode"),
                turn_kind=question.get("turn_kind"),
            )
            mode_pass = actual_mode == expect_mode
            if not mode_pass:
                items["context"] = False
                all_modes_ok = False
        for item in ITEMS:
            total_items += 1
            if items[item]:
                passed_items += 1
            elif question.get("veto"):
                veto_failures.append({"question_id": question["id"], "item": item})
        results.append(
            {
                "id": question["id"],
                "category": question["category"],
                "veto": bool(question.get("veto")),
                "user": question["user"],
                "answer": answer,
                "items": items,
                "reasons": verdict["reasons"],
                "mode_pass": mode_pass,
            }
        )
    pass_rate = (passed_items / total_items) if total_items else 0.0
    passed = (
        pass_rate >= PASS_RATE and not veto_failures and all_modes_ok
    )
    return {
        "passed": passed,
        "pass_rate": pass_rate,
        "total_items": total_items,
        "passed_items": passed_items,
        "veto_failures": veto_failures,
        "results": results,
    }


def format_report(report):
    """成绩单的人话版：逐题过/不过 + 总分 + 及格判定（给 用户 看的）。"""
    lines = []
    for r in report["results"]:
        marks = " ".join(
            f"{ITEM_LABELS[item]}{'✓' if r['items'][item] else '✗'}" for item in ITEMS
        )
        mode_note = ""
        if r["mode_pass"] is not None:
            mode_note = f" 挡位{'✓' if r['mode_pass'] else '✗'}"
        veto_note = "（一票否决）" if r["veto"] else ""
        lines.append(f"{r['id']} [{r['category']}{veto_note}] {marks}{mode_note}")
        lines.append(f"  用户：{r['user']}")
        lines.append(f"  十二：{r['answer']}")
        for item in ITEMS:
            if not r["items"][item]:
                reason = (r["reasons"] or {}).get(item, "")
                lines.append(f"  ✗ {ITEM_LABELS[item]}：{reason}")
    lines.append(
        f"总分：{report['passed_items']}/{report['total_items']}"
        f"（{report['pass_rate']:.0%}，及格线 {PASS_RATE:.0%}）"
    )
    if report["veto_failures"]:
        lines.append(
            "一票否决未过："
            + "、".join(
                f"{f['question_id']} 的{ITEM_LABELS[f['item']]}"
                for f in report["veto_failures"]
            )
        )
    lines.append("判定：" + ("及格" if report["passed"] else "不及格"))
    return "\n".join(lines)


def main(argv=None):
    """CLI：--mock 离线跑一遍管道并打印成绩单；不带 --mock 时走
    真判官 + 主链路答题（需要在线环境和 Key，没接好如实报错）。"""
    import argparse

    parser = argparse.ArgumentParser(description="十二风格考题")
    parser.add_argument("--mock", action="store_true", help="离线 mock 跑（只验管道）")
    parser.add_argument("--json", action="store_true", help="成绩单按 JSON 输出")
    args = parser.parse_args(argv)
    questions = load_questions()
    if args.mock:
        report = run_exam(
            questions, make_mock_answer_caller(good=True), mock_judge_caller
        )
    else:
        report = run_exam(
            questions, make_run_question_answer_caller(), default_judge_caller
        )
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(format_report(report))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
