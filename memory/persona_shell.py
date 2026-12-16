# memory/persona_shell.py（追加决定八：性情区原件在壳，2026-11-25 补建）
#
# 决定八（用户 2026-11-24 终审 17 条后拍板，2026-11-25 拍板
# 「17 条替换壳里旧 10 条」）：
#   - 性情区＋破甲词的原件放在十二的壳（程序基底）上——就是仓库
#     根的 SOUL.md，标记之间的那段条文；
#   - 核心记忆里那份是逐字复印件，带只读投影标记，整理员/判官/
#     降级都不许碰（落点在 sqlite_store：persona_projection 标记
#     + _is_core_protected_row + protection_tier=pinned 不占座）；
#   - 注入从壳原件生成（本模块 build_persona_block；main.py 每轮
#     拼装时从壳现读，不读记忆复印件）；
#   - 复印单向：壳→记忆。记忆侧的改动永远不许反写壳；
#   - 壳与复印件冲突：挂起问 用户 裁定，程序不自决、不默默覆盖
#     （校验与挂问在 sqlite_store.verify_persona_consistency）。
#
# 本模块只做纯文件/文本活：读壳、摘条文段、算哈希、拼注入块。
# 不读库、不写库、不联网；写记忆与挂问都归 sqlite_store。
#
# 灵魂段（2026-12-03 用户 拍板入壳）：本地灵魂文件全文（审阅方
# 勾勒、用户 2026-12-02 点头通过）与 17 条并行入壳——同一套
# 机制（原件在壳、注入从壳生成、核心里只读投影、冲突挂问），
# 但两段是两份东西：17 条是骨（规矩），灵魂是血肉（性情），
# 标记、投影、同步、校验各走各的，互不合并、互不覆盖。

import hashlib
from pathlib import Path

# 条文段在 SOUL.md 里的定界标记：逐字复印件就是这两行之间的
# 内容（首尾空白不算）。改条文只改标记之间，别动标记本身。
CLAUSES_BEGIN = "<!-- PERSONA_CLAUSES_BEGIN -->"
CLAUSES_END = "<!-- PERSONA_CLAUSES_END -->"

# 灵魂段在 SOUL.md 里的定界标记（与条文段并行、互不相干）。
ESSENCE_BEGIN = "<!-- SOUL_ESSENCE_BEGIN -->"
ESSENCE_END = "<!-- SOUL_ESSENCE_END -->"

# 注入块上限：和回锚加强版同量级（2400 字）。17 条正文约 700
# 字，正常永远到不了顶；封顶是防壳文件被误写成长文时撑爆提示词。
PERSONA_MAX_CHARS = 2400

# 灵魂全文约 1400 字，上限同取 2400：装得下全文、留生长余量，
# 同样防误写撑爆提示词。
ESSENCE_MAX_CHARS = 2400

PERSONA_TITLE = "【性情区·壳原件】"

_PERSONA_HEADER = (
    PERSONA_TITLE
    + "以下是 用户 钉死的性情条文（原件在壳 SOUL.md，逐字为准）："
)

ESSENCE_TITLE = "【灵魂·壳原件】"

_ESSENCE_HEADER = (
    ESSENCE_TITLE
    + "以下是 用户 认下的本地灵魂文件全文（原件在壳 SOUL.md，"
    "逐字为准；它与性情条文并行——条文是规矩、这份是性情，"
    "真有冲突以 用户 当下的话为准）："
)


def default_shell_path():
    """壳 SOUL.md 的默认位置：仓库根（本文件在 memory/ 下）。"""
    return Path(__file__).resolve().parents[1] / "SOUL.md"


def _extract_between(soul_md_text, begin, end):
    """摘出两个定界标记之间的段（逐字，剥首尾空白）。

    标记缺失/顺序不对/段为空都返回 None——摘不出来就当没有原件，
    调用方不许拿别的内容冒充（注入宁可不带、同步宁可不印）。
    """
    if not soul_md_text:
        return None
    start = soul_md_text.find(begin)
    stop = soul_md_text.find(end)
    if start < 0 or stop < 0 or stop <= start:
        return None
    body = soul_md_text[start + len(begin):stop].strip()
    return body or None


def extract_clauses_text(soul_md_text):
    """从 SOUL.md 全文里摘出标记之间的条文段（逐字，剥首尾空白）。"""
    return _extract_between(soul_md_text, CLAUSES_BEGIN, CLAUSES_END)


def read_shell_clauses(path=None):
    """读壳原件的条文段；读不到/摘不出返回 None（不抛）。"""
    p = Path(path) if path else default_shell_path()
    try:
        return extract_clauses_text(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def extract_essence_text(soul_md_text):
    """从 SOUL.md 全文里摘出标记之间的灵魂段（逐字，剥首尾空白）。"""
    return _extract_between(soul_md_text, ESSENCE_BEGIN, ESSENCE_END)


def read_shell_essence(path=None):
    """读壳原件的灵魂段；读不到/摘不出返回 None（不抛）。"""
    p = Path(path) if path else default_shell_path()
    try:
        return extract_essence_text(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def clauses_sha256(text):
    """条文段的哈希：同步/校验三方对照（壳、复印件、上次重印戳）。"""
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def build_persona_block(clauses_text, max_chars=PERSONA_MAX_CHARS):
    """把壳原件条文段拼成每轮注入块。空段返回空串（不带）。

    超上限时截断加省略号（同 reanchor 第一条的口径：带一条截断
    的也比一条不带强）；正常 17 条远不到顶。
    """
    text = (clauses_text or "").strip()
    if not text:
        return ""
    block = _PERSONA_HEADER + "\n" + text
    if len(block) > max_chars:
        block = block[:max_chars] + "…"
    return block


def build_essence_block(essence_text, max_chars=ESSENCE_MAX_CHARS):
    """把壳原件灵魂段拼成每轮注入块。空段返回空串（不带）。

    截断口径同 build_persona_block；灵魂全文约 1400 字，正常
    远不到顶。
    """
    text = (essence_text or "").strip()
    if not text:
        return ""
    block = _ESSENCE_HEADER + "\n" + text
    if len(block) > max_chars:
        block = block[:max_chars] + "…"
    return block


# ---------- 人格层三段（2026-12-08 人格层施工） ----------
#
# 与条文段、灵魂段并行入壳的另外三段，各走各的标记、互不相干：
#   - RESPONSE_PRINCIPLES：13 条回话判断标准（《十二手感根治
#     方案》第三节①定稿版，用户 2026-12-06 拍板），每条带示例；
#   - PERSONA_SAMPLES：12 段说话样本（第一稿，用户 待审味），
#     是原则的活例子——灵魂稿定它是谁，样本定它怎么开口；
#   - APPENDED_RULES：纠正闭环的追加规矩区（方案第三节③）：
#     审阅方提炼好的规矩只许往这里追加（append_rule_to_shell），
#     撤销只改状态留痕（revoke_appended_rule），不删原文。
# 三段都是原件在壳、注入从壳现读生成；不进核心投影（那是决定
# 八给条文/灵魂两段的格局，新段不碰它）。

import re as _re

PRINCIPLES_BEGIN = "<!-- RESPONSE_PRINCIPLES_BEGIN -->"
PRINCIPLES_END = "<!-- RESPONSE_PRINCIPLES_END -->"
SAMPLES_BEGIN = "<!-- PERSONA_SAMPLES_BEGIN -->"
SAMPLES_END = "<!-- PERSONA_SAMPLES_END -->"
APPENDED_BEGIN = "<!-- APPENDED_RULES_BEGIN -->"
APPENDED_END = "<!-- APPENDED_RULES_END -->"

# 原则 13 条＋示例约 1900 字、样本 12 段约 1100 字：上限留出生长
# 余量，同样防误写撑爆提示词。
PRINCIPLES_MAX_CHARS = 6000
SAMPLES_MAX_CHARS = 4200
APPENDED_MAX_CHARS = 3000

PRINCIPLES_TITLE = "【回话原则·壳原件】"
_PRINCIPLES_HEADER = (
    PRINCIPLES_TITLE
    + "以下是 用户 定稿的回话判断标准（原件在壳 SOUL.md）：回话的"
    "长短、问与不问，全按这 13 条现场判断。系统规矩里写死的段数、"
    "字数、条数上限只是防喷涌的护栏，不是目标——短到说不清、漏掉"
    "要紧事，同样算没按原则办："
)

SAMPLES_TITLE = "【说话样本·壳原件】"
_SAMPLES_HEADER = (
    SAMPLES_TITLE
    + "以下是 用户 认下的说话样本（原件在壳 SOUL.md）：这是你说话"
    "的样子——语气、长短、接法照样本来，不是让你逐字背台词："
)

APPENDED_TITLE = "【追加规矩·壳原件】"
_APPENDED_HEADER = (
    APPENDED_TITLE
    + "以下是纠正闭环追加给你的规矩（原件在壳 SOUL.md，用户 的"
    "不满经审阅方提炼而成）：和回话原则同等效力，冲突时以追加规矩"
    "（更新的）为准："
)


def _build_block(header, text, max_chars):
    """拼注入块的通用口径：空段返回空串；超上限截断加省略号。"""
    body = (text or "").strip()
    if not body:
        return ""
    block = header + "\n" + body
    if len(block) > max_chars:
        block = block[:max_chars] + "…"
    return block


def extract_principles_text(soul_md_text):
    """从 SOUL.md 全文里摘出回话原则段（逐字，剥首尾空白）。"""
    return _extract_between(soul_md_text, PRINCIPLES_BEGIN, PRINCIPLES_END)


def read_shell_principles(path=None):
    """读壳原件的原则段；读不到/摘不出返回 None（不抛）。"""
    p = Path(path) if path else default_shell_path()
    try:
        return extract_principles_text(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def build_principles_block(principles_text, max_chars=PRINCIPLES_MAX_CHARS):
    """把原则段拼成每轮注入块。空段返回空串（不带）。"""
    return _build_block(_PRINCIPLES_HEADER, principles_text, max_chars)


def extract_samples_text(soul_md_text):
    """从 SOUL.md 全文里摘出说话样本段（逐字，剥首尾空白）。"""
    return _extract_between(soul_md_text, SAMPLES_BEGIN, SAMPLES_END)


def read_shell_samples(path=None):
    """读壳原件的样本段；读不到/摘不出返回 None（不抛）。"""
    p = Path(path) if path else default_shell_path()
    try:
        return extract_samples_text(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def build_samples_block(samples_text, max_chars=SAMPLES_MAX_CHARS):
    """把样本段拼成每轮注入块。空段返回空串（不带）。"""
    return _build_block(_SAMPLES_HEADER, samples_text, max_chars)


def extract_appended_text(soul_md_text):
    """从 SOUL.md 全文里摘出追加规矩段（逐字，剥首尾空白）。"""
    return _extract_between(soul_md_text, APPENDED_BEGIN, APPENDED_END)


def read_shell_appended(path=None):
    """读壳原件的追加规矩段；读不到/摘不出返回 None（不抛）。"""
    p = Path(path) if path else default_shell_path()
    try:
        return extract_appended_text(p.read_text(encoding="utf-8"))
    except Exception:
        return None


# 追加规矩条目头：【追加规矩 R<编号>｜<元信息>】，元信息里带
# 日期、提炼者和来源；撤销时在元信息尾部加「状态：已撤销 <日期>」。
_APPENDED_ENTRY_RE = _re.compile(r"【追加规矩\s+(R\d+)｜([^】]*)】")


def parse_appended_entries(segment_text):
    """把追加规矩段拆成条目列表：[{id, meta, body, revoked}]。

    段头的说明行（没有条目头）不算条目。revoked 只认条目头元信息
    里写了「已撤销」——正文里提到这两个字不算。
    """
    text = segment_text or ""
    entries = []
    matches = list(_APPENDED_ENTRY_RE.finditer(text))
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        entries.append(
            {
                "id": m.group(1),
                "meta": m.group(2).strip(),
                "body": text[m.end():end].strip(),
                "revoked": "已撤销" in m.group(2),
            }
        )
    return entries


def build_appended_rules_block(segment_text, max_chars=APPENDED_MAX_CHARS):
    """把追加规矩段拼成注入块：只带未撤销的条目；一条没有返回空串。"""
    active = [e for e in parse_appended_entries(segment_text) if not e["revoked"]]
    if not active:
        return ""
    body = "\n\n".join(
        f"【追加规矩 {e['id']}｜{e['meta']}】\n{e['body']}" for e in active
    )
    return _build_block(_APPENDED_HEADER, body, max_chars)


# ---------- 追加规矩的写入通道（纠正闭环入壳口，人格层第 3 件） ----------
#
# 纪律（方案第三节③）：只许追加、不许改旧文；每条带日期、来源
# 原话、提炼者；撤销只在条目头里加状态留痕、不删原文，随时可
# 查、可回滚（把状态改回去即恢复注入）。编号 R1、R2……只增不
# 复用（撤销过的号也不许再用，免得账对不上）。
# 写壳的只有这条通道和人工改版：本模块其他函数全是只读的；
# sqlite_store 那边永远不写壳（决定八的老规矩不破）。


def _shanghai_today():
    """今天（Asia/Shanghai）：追加/撤销留痕的默认日期。"""
    from datetime import datetime
    from zoneinfo import ZoneInfo

    return datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y-%m-%d")


def _next_rule_id(entries):
    top = 0
    for e in entries:
        try:
            top = max(top, int(str(e["id"])[1:]))
        except (ValueError, IndexError, KeyError):
            continue
    return f"R{top + 1}"


def append_rule_to_shell(rule_body, *, source_quote, refiner="审阅方",
                         date=None, path=None):
    """把一条提炼好的规矩追加进壳的 APPENDED_RULES 段，返回新编号（如 "R1"）。

    参数 rule_body：规矩正文（行为＋示例，一条一段）；
    source_quote：用户 的原话（因为哪句话提炼的，留痕）；
    refiner：提炼者（默认审阅方——提炼是审阅方的人工步，十二不许
    给自己写规矩，调用方别传十二）。壳里没有追加段时抛
    ValueError（不许把规矩写到别的地方冒充入壳）。
    """
    p = Path(path) if path else default_shell_path()
    text = p.read_text(encoding="utf-8")
    start = text.find(APPENDED_BEGIN)
    stop = text.find(APPENDED_END)
    if start < 0 or stop < 0 or stop <= start:
        raise ValueError("壳里没有 APPENDED_RULES 段，追加规矩无处落。")
    segment = text[start + len(APPENDED_BEGIN):stop]
    entries = parse_appended_entries(segment)
    rule_id = _next_rule_id(entries)
    date = date or _shanghai_today()
    header = (
        f"【追加规矩 {rule_id}｜{date}｜提炼：{refiner}"
        f"｜源于用户原话：「{source_quote}」】"
    )
    new_segment = segment.rstrip() + f"\n\n{header}\n{rule_body.strip()}\n"
    new_text = text[:start + len(APPENDED_BEGIN)] + new_segment + text[stop:]
    p.write_text(new_text, encoding="utf-8")
    return rule_id


def revoke_appended_rule(rule_id, *, date=None, path=None):
    """撤销一条追加规矩：只在条目头里加「状态：已撤销 <日期>」留痕。

    原文一个字不删（可查、可回滚——把状态去掉即恢复注入）。
    撤销成功返回 True；本来就已撤销返回 False；没有这条抛
    KeyError；壳里没有追加段抛 ValueError。
    """
    p = Path(path) if path else default_shell_path()
    text = p.read_text(encoding="utf-8")
    start = text.find(APPENDED_BEGIN)
    stop = text.find(APPENDED_END)
    if start < 0 or stop < 0 or stop <= start:
        raise ValueError("壳里没有 APPENDED_RULES 段，无规矩可撤销。")
    segment = text[start + len(APPENDED_BEGIN):stop]
    entries = parse_appended_entries(segment)
    target = None
    for e in entries:
        if e["id"] == rule_id:
            target = e
            break
    if target is None:
        raise KeyError(f"追加规矩里没有这条：{rule_id}")
    if target["revoked"]:
        return False
    date = date or _shanghai_today()
    old_header = f"【追加规矩 {rule_id}｜{target['meta']}】"
    new_header = f"【追加规矩 {rule_id}｜{target['meta']}｜状态：已撤销 {date}】"
    assert old_header in segment
    new_segment = segment.replace(old_header, new_header, 1)
    new_text = text[:start + len(APPENDED_BEGIN)] + new_segment + text[stop:]
    p.write_text(new_text, encoding="utf-8")
    return True
