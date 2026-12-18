from __future__ import annotations

import math
import re
from dataclasses import dataclass

from .config import SplitConfig
from .patterns import (
    CLOSE_TO_FAMILY,
    CLOSING_ATTACH_CHARS,
    L1_PUNCT,
    L3_PUNCT,
    OPEN_TO_FAMILY,
    QUOTE_OPEN_TO_CLOSE,
    SOFT_CONJ_RE,
)
from .duration import estimate_read_units


# ---------------------------------------------------------------------------
# 分级标点切分器（安全配对括号 / 引号区间保护）
# ---------------------------------------------------------------------------

@dataclass
class AtomUnit:
    text: str
    end_level: str          # L1 / L2 / L3 / L4
    units: float
    boundary: str | None = None   # para: 段落边界; label: 标签行边界; None: 非块的最后一项


def _find_paired_spans(text: str, max_len: int, protect_quotes: bool = True) -> list[tuple[int, int]]:
    """
    预扫描所有真正成对闭合、且长度 <= max_len 的括号/书名号与短引号区间。
    关键边界修正：
    - 引号末尾紧贴右引号的句末标点（如 `。”` / `？”` / `！”` / `……”`）是整个引语的终结点，
      保护区右边界必须收缩到这些句末标点之前，绝不能吞掉引语结尾的 L1 切点！
    - 未闭合的残缺左括号不会产生保护区间，彻底避免锁死后续整段标点。
    """
    spans: list[tuple[int, int]] = []

    # 1. 括号/书名号家族配对（支持全半角跨配，如 [弗兰德斯］）
    p_stack: list[tuple[str, int]] = []
    for idx, ch in enumerate(text):
        if ch in OPEN_TO_FAMILY:
            p_stack.append((OPEN_TO_FAMILY[ch], idx))
        elif ch in CLOSE_TO_FAMILY:
            fam = CLOSE_TO_FAMILY[ch]
            for k in range(len(p_stack) - 1, -1, -1):
                if p_stack[k][0] == fam:
                    _, st = p_stack[k]
                    del p_stack[k:]
                    if (idx - st) <= max_len:
                        spans.append((st, idx))
                    break

    # 2. 引号配对（仅首轮 L1 保护短引文内部，且不遮蔽右引号前的句末终止标点）
    if protect_quotes:
        q_stack: list[tuple[str, int]] = []
        for idx, ch in enumerate(text):
            if ch in QUOTE_OPEN_TO_CLOSE:
                q_stack.append((QUOTE_OPEN_TO_CLOSE[ch], idx))
            elif q_stack and ch == q_stack[-1][0]:
                _, st = q_stack.pop()
                if (idx - st) <= max_len:
                    ed = idx
                    # 收缩保护区，放行紧贴右引号前的句末标点（。” ？” ！” ……”）
                    while ed > st + 1 and text[ed - 1] in ("。", "！", "？", "!", "?", "…"):
                        ed -= 1
                    if ed > st:
                        spans.append((st, ed))

    return spans


OPENING_CHARS = "“‘「『（(《〈【［[〔"
ASCII_ABBRS = {"Mr", "Mrs", "Ms", "Dr", "St", "No", "vs", "etc", "e.g", "i.e", "U.S", "U.K", "a.m", "p.m", "sth", "sb", "Prof", "Jr", "Sr", "Co", "Ltd", "Inc", " Ave", " Blvd", " Rd", " Ct", "approx", "dept", "est"}


def _ascii_punct_level(text: str, i: int, n: int, allowed_levels: set[str]) -> str | None:
    """判定中英混排行里位置 i 处的半角标点是否可作切点（须处于英文语境，且排除小数/缩写/题号）。"""
    prev = text[i - 1] if i > 0 else ""
    nxt = text[i + 1] if i + 1 < n else ""
    if not re.fullmatch(r"[A-Za-z0-9”’)\]]", prev):
        return None
    after_ok = nxt == "" or nxt.isspace() or nxt in "“‘\"'"
    ch = text[i]
    if ch in ".!?" and "L1" in allowed_levels and after_ok:
        tok = re.search(r"([A-Za-z.]{1,6}|\d{1,2})$", text[max(0, i - 6):i])
        if tok and (tok.group(1) in ASCII_ABBRS or (tok.group(1).isdigit() and re.search(r"(?:^|[。！？；]\s*)\d{1,2}$", text[:i]))):
            return None
        return "L1"
    if ch in ";:" and "L2" in allowed_levels and (nxt == "" or nxt.isspace()):
        return "L2"
    if ch == "," and "L3" in allowed_levels:
        if prev.isdigit() and nxt.isdigit():
            # 千分位（1,000）不是切点；数表/数列里的分隔逗号（16,16.1,16.2）是切点
            return None if re.match(r"\d{3}(?!\d)", text[i + 1:]) else "L3"
        if after_ok or re.fullmatch(r"[A-Za-z]", nxt) is not None:
            return "L3"
    return None


def _tail_level(tail: str, is_zh: bool) -> str:
    """无显式切点的尾段，按其真实结尾标点判定级别（无标点则视为 L4 硬边界）。"""
    t = tail.rstrip().rstrip("”’」』）)】］]〕》〉\"'")
    if is_zh:
        if t.endswith(("……", "。", "！", "？")):
            return "L1"
        if t.endswith(("——", "；", "：")):
            return "L2"
        if t.endswith("，"):
            return "L3"
    else:
        if re.search(r"[.!?]$", t):
            return "L1"
        if re.search(r"[;:]$", t):
            return "L2"
        if t.endswith(","):
            return "L3"
    return "L4"


def _find_split_points(
    text: str,
    allowed_levels: set[str],
    is_zh: bool,
    max_atomic_span: int = 38,
    protect_quotes: bool = True,
) -> list[tuple[int, str]]:
    """
    扫描字符串找出合法切分点 (end_index, level)。
    保护规则：
    1. 安全配对的括号/书名号与短引文（<= max_atomic_span 字符）内部绝不切分。
    2. 未闭合的残缺括号不会锁死后续切分。
    3. 切在标点后自动吸收连用标点（？！……）与右闭合符号（”’」』）)】］]〕》〉）。
    4. 保护 `XX说：“` 不在冒号后切出孤立说话人前缀。
    """
    n = len(text)
    points: list[tuple[int, str]] = []
    protected = _find_paired_spans(text, max_len=max_atomic_span, protect_quotes=protect_quotes)

    def is_protected(pos: int) -> bool:
        for st, ed in protected:
            if st <= pos < ed:
                return True
        return False

    i = 0
    while i < n:
        if is_protected(i):
            i += 1
            continue

        ch = text[i]
        level: str | None = None
        step = 1

        if is_zh:
            two = text[i:i + 2]
            if two == "……" and "L1" in allowed_levels:
                level = "L1"
                step = 2
            elif two == "——" and "L2" in allowed_levels:
                if i > 2:
                    level = "L2"
                    step = 2
            elif ch in L1_PUNCT and "L1" in allowed_levels:
                level = "L1"
            elif ch == "；" and "L2" in allowed_levels:
                level = "L2"
            elif ch == "：" and "L2" in allowed_levels:
                nxt = text[i + 1] if i + 1 < n else ""
                if nxt in ("“", "‘", "「", "『"):
                    i += 1
                    continue
                prev_cut = points[-1][0] if points else 0
                if (i - prev_cut) < 10:
                    i += 1
                    continue
                level = "L2"
            elif ch in L3_PUNCT and "L3" in allowed_levels:
                level = "L3"
            elif ch in ".!?,;:":
                # 中文块内夹带的英文（英汉对照行）：英文标点同样作为切点
                level = _ascii_punct_level(text, i, n, allowed_levels)
        else:
            if ch in ".!?" and "L1" in allowed_levels:
                is_decimal = (ch == "." and i > 0 and i + 1 < n and text[i - 1].isdigit() and text[i + 1].isdigit())
                is_abbr = (ch == "." and re.search(r"\b(?:Mr|Mrs|Ms|Dr|St|No|vs|etc|e\.g|i\.e)$", text[:i]))
                is_enum = (ch == "." and re.search(r"(?:^|[.!?;]\s)\d{1,2}$", text[:i]))
                if not is_decimal and not is_abbr and not is_enum:
                    level = "L1"
            elif ch in ";:" and "L2" in allowed_levels:
                level = "L2"
            elif ch == "," and "L3" in allowed_levels:
                if not (i > 0 and i + 1 < n and text[i - 1].isdigit() and text[i + 1].isdigit()) or re.match(r"\d{3}(?!\d)", text[i + 1:]):
                    level = "L3"
            elif ch in "，；：" and ch in L3_PUNCT and "L3" in allowed_levels:
                level = "L3"
            elif ch in "；：" and "L2" in allowed_levels:
                level = "L2"

        if level is None:
            i += 1
            continue

        end = i + step
        # 连续吸收 句末标点 / 闭合符号 / 引号后残留的分句标点（如 `？”。` `！”，`），避免下一片段以标点开头
        moved = True
        while moved and end < n:
            moved = False
            while end < n and text[end] in "。！？….!?" + "".join(CLOSING_ATTACH_CHARS):
                end += 1
                moved = True
            if level in ("L1", "L2"):
                while end < n and text[end] in "，、；：,;:":
                    end += 1
                    moved = True
        while end > i + 1 and text[end - 1] in OPENING_CHARS:
            end -= 1
        if not is_zh:
            while end < n and text[end] == " ":
                end += 1

        points.append((end, level))
        i = end

    return points


def _split_by_levels(
    text: str,
    allowed_levels: set[str],
    is_zh: bool,
    cfg: SplitConfig,
    protect_quotes: bool = True,
) -> list[AtomUnit]:
    pts = _find_split_points(text, allowed_levels, is_zh, protect_quotes=protect_quotes)
    atoms: list[AtomUnit] = []
    start = 0
    for end, lvl in pts:
        seg = text[start:end].strip()
        if seg:
            atoms.append(AtomUnit(seg, lvl, estimate_read_units(seg, cfg)))
        start = end
    tail = text[start:].strip()
    if tail:
        atoms.append(AtomUnit(tail, _tail_level(tail, is_zh), estimate_read_units(tail, cfg)))
    return atoms


def _fallback_split_long_atom(atom: AtomUnit, is_zh: bool, cfg: SplitConfig, depth: int = 0) -> list[AtomUnit]:
    """对极少数没有任何逗号且超过 hard_max 的超长片段，按 顿号 -> 行内题号 -> 连词 -> 安全字符边界 逐级兜底。"""
    s = atom.text
    if atom.units <= cfg.hard_max_units or depth >= 6:
        return [atom]

    def _finish(pieces: list[str]) -> list[AtomUnit]:
        out: list[AtomUnit] = []
        for k, piece in enumerate(pieces):
            piece = piece.strip()
            if not piece:
                continue
            lvl = atom.end_level if k == len(pieces) - 1 else "L4"
            sub = AtomUnit(piece, lvl, estimate_read_units(piece, cfg))
            out.extend(_fallback_split_long_atom(sub, is_zh, cfg, depth + 1))
        return out

    if is_zh:
        # 1) 安全括号/引号之外的顿号
        if "、" in s:
            protected = _find_paired_spans(s, max_len=40, protect_quotes=False)
            pieces: list[str] = []
            last = 0
            for idx, ch in enumerate(s):
                if ch == "、" and not any(st <= idx < ed for st, ed in protected):
                    pieces.append(s[last:idx + 1])
                    last = idx + 1
            if last < len(s):
                pieces.append(s[last:])
            if len(pieces) > 1:
                return _finish(pieces)

        # 2) 行内题号（如“1.选择工具2.铅笔工具3.填充工具”）
        protected = _find_paired_spans(s, max_len=40, protect_quotes=False)
        cuts = [
            mt.start()
            for mt in re.finditer(r"(?<![\d\.．])\d{1,2}[\.、．](?=[一-鿿A-Za-z])", s)
            if mt.start() >= 4 and not any(st <= mt.start() < ed for st, ed in protected)
        ]
        if cuts:
            pieces = [s[:cuts[0]]] + [s[c1:c2] for c1, c2 in zip(cuts, cuts[1:])] + [s[cuts[-1]:]]
            return _finish(pieces)

        # 3) 连词前
        cuts = [m.start() for m in SOFT_CONJ_RE.finditer(s) if m.start() >= 10]
        if cuts:
            target_pos = len(s) // max(2, math.ceil(atom.units / cfg.target_units))
            best = min(cuts, key=lambda p: abs(p - target_pos))
            return _finish([s[:best], s[best:]])

    # 4) 最终按均衡字符/词边界硬切（不让左引号/左括号落在片段尾部，不让标点落在片段首部）
    k = max(2, math.ceil(atom.units / cfg.target_units))
    if not is_zh and " " in s:
        words = s.split(" ")
        step = max(1, math.ceil(len(words) / k))
        return _finish([" ".join(words[idx:idx + step]) for idx in range(0, len(words), step)])
    if not re.search(r"[一-鿿]", s):
        # 不含汉字的超长串（算式表、英文表格单元）：先按分隔符切，仍超长再按字符硬切
        tokens = re.split(r"(?<=[/,，;；])|\s+", s)
        groups: list[str] = []
        cur = ""
        for tk in tokens:
            if cur and estimate_read_units(cur + tk, cfg) > cfg.target_units:
                groups.append(cur)
                cur = ""
            cur += tk
        if cur:
            groups.append(cur)
        if len(groups) > 1:
            return _finish(groups)
        step = max(1, math.ceil(len(s) / k))
        return _finish([s[idx:idx + step] for idx in range(0, len(s), step)])

    step = max(1, math.ceil(len(s) / k))
    pieces = []
    pos = 0
    while pos < len(s):
        nxt = min(len(s), pos + step)
        if nxt < len(s):
            while nxt > pos + 6 and s[nxt - 1] in OPENING_CHARS:
                nxt -= 1
            while nxt < len(s) and s[nxt] in "，。！？；：、”’）)》】]":
                nxt += 1
        pieces.append(s[pos:nxt])
        pos = nxt
    return _finish(pieces)


def strip_trailing_openers(text: str) -> str:
    """去掉行尾不成对的左引号/左括号（OCR 丢失后续内容或引号方向错乱留下的残片）。"""
    pairs = [("“", "”"), ("‘", "’"), ("（", "）"), ("(", ")"), ("《", "》"), ("〈", "〉"), ("【", "】"),
             ("[", "]"), ("［", "］"), ("〔", "〕"), ("「", "」"), ("『", "』")]
    while True:
        t = text.rstrip()
        hit = next((o for o, c in pairs if t.endswith(o) and t.count(o) > t.count(c)), None)
        if hit is None:
            return text
        text = t[:-1]


def decompose_to_atoms(text: str, is_zh: bool, cfg: SplitConfig, boundary: str = "para") -> list[AtomUnit]:
    """
    自顶向下分层拆解：
    - 先按 L1 切成完整句子（保护短引文整体）；
    - 超长句第一步先解除引号保护，优先在引号内 L1 句末标点拆开；
    - 仍超长时再逐级降级按 L2 -> L3 -> L4 拆成细粒度子句；
    - 标记块的最后一项 boundary（para / label）供跨短段 DP 参考。
    """
    text = strip_trailing_openers(text)
    l1_atoms = _split_by_levels(text, {"L1"}, is_zh, cfg, protect_quotes=True)
    result: list[AtomUnit] = []
    for a in l1_atoms:
        if a.units <= cfg.soft_max_units:
            result.append(a)
            continue
        # 优先解除引号保护，尝试在引文内部的 L1 句末标点切分
        unq_l1 = _split_by_levels(a.text, {"L1"}, is_zh, cfg, protect_quotes=False)
        for u in unq_l1:
            if u.units <= cfg.soft_max_units:
                result.append(u)
                continue
            l2_atoms = _split_by_levels(u.text, {"L1", "L2"}, is_zh, cfg, protect_quotes=False)
            for b in l2_atoms:
                if b.units <= cfg.soft_max_units:
                    result.append(b)
                    continue
                l3_atoms = _split_by_levels(b.text, {"L1", "L2", "L3"}, is_zh, cfg, protect_quotes=False)
                for c in l3_atoms:
                    if c.units <= cfg.hard_max_units:
                        result.append(c)
                    else:
                        result.extend(_fallback_split_long_atom(c, is_zh, cfg))
    if result:
        result[-1].boundary = boundary
        if boundary == "label" and result[-1].end_level == "L4":
            result[-1].end_level = "L2"   # 标签行边界：真实换行但无标点，切点代价取中
    return result


# ---------------------------------------------------------------------------
# 一维 DP 全局最优打包（支持同级短段合并 + 硬禁跨句半截）
# ---------------------------------------------------------------------------

def _end_level_penalty(level: str, cfg: SplitConfig) -> float:
    return {
        "L1": cfg.penalty_cut_l1,
        "L2": cfg.penalty_cut_l2,
        "L3": cfg.penalty_cut_l3,
        "L4": cfg.penalty_cut_l4,
    }.get(level, cfg.penalty_cut_l4)


def pack_atoms_dp(atoms: list[AtomUnit], is_zh: bool, cfg: SplitConfig) -> list[tuple[str, str, bool]]:
    """
    对一段（或同级短段群）的原子单元序列执行全局最优切分：
    返回 [(segment_text, end_level, boundary), ...]
    """
    m = len(atoms)
    if m == 0:
        return []
    if m == 1:
        return [(atoms[0].text, atoms[0].end_level, atoms[0].boundary)]

    joiner = "" if is_zh else " "
    INF = 1e18
    dp = [INF] * (m + 1)
    prev = [-1] * (m + 1)
    dp[0] = 0.0

    for i in range(m):
        if dp[i] >= INF:
            continue
        acc_text = ""
        has_internal_l1 = False
        crossed_paras = 0
        crossed_labels = 0

        for j in range(i, m):
            if j > i:
                acc_text += joiner
                if atoms[j - 1].end_level == "L1":
                    has_internal_l1 = True
                if atoms[j - 1].boundary == "para":
                    crossed_paras += 1
                elif atoms[j - 1].boundary == "label":
                    crossed_labels += 1
            acc_text += atoms[j].text
            seg_units = estimate_read_units(acc_text, cfg)

            if seg_units > cfg.hard_max_units and j > i:
                break

            end_lvl = atoms[j].end_level

            # 硬约束 1：绝不把“上一完整句 + 下一句的半截逗号/分号”拼在一起！
            if cfg.forbid_cross_l1_to_weak and has_internal_l1 and end_lvl in ("L2", "L3", "L4"):
                continue

            # 硬约束 2：跨段合并时，禁止把下一段“未闭合左引号（长引文开头）”吸进上一段末尾
            if crossed_paras > 0 and acc_text.count("“") > acc_text.count("”"):
                continue

            # 1. 长度偏离代价
            diff = seg_units - cfg.target_units
            cost = diff * diff
            if seg_units < cfg.hard_min_units:
                cost += cfg.penalty_hard_under
            elif seg_units < cfg.soft_min_units or seg_units > cfg.soft_max_units:
                cost += cfg.penalty_soft_out

            # 2. 切点标点自然度代价（段群末尾不惩罚）
            if j < m - 1:
                cost += _end_level_penalty(end_lvl, cfg)

            # 3. 跨段轻度惩罚（仅当单段偏短时才跨自然段合并）
            if crossed_paras > 0:
                cost += crossed_paras * cfg.penalty_cross_para
            if crossed_labels > 0:
                cost += crossed_labels * cfg.penalty_cross_label

            cand = dp[i] + cost
            if cand < dp[j + 1]:
                dp[j + 1] = cand
                prev[j + 1] = i

    # 回溯最优路径
    spans: list[tuple[int, int]] = []
    cur = m
    while cur > 0:
        p = prev[cur]
        if p < 0:
            p = cur - 1
        spans.append((p, cur))
        cur = p
    spans.reverse()

    segments: list[tuple[str, str, str | None]] = []
    for st, ed in spans:
        seg_text = joiner.join(a.text for a in atoms[st:ed]).strip()
        end_lvl = atoms[ed - 1].end_level
        segments.append((seg_text, end_lvl, atoms[ed - 1].boundary))
    return segments
