from __future__ import annotations


from .config import SplitConfig
from .patterns import CJK_RE, EN_WORD_RE, NUM_TOKEN_RE


# ---------------------------------------------------------------------------
# 朗读长度估算
# ---------------------------------------------------------------------------

def estimate_number_read_units(token: str) -> float:
    """估算阿拉伯数字串（年份/小数/时间/百分数/编号）展开为中文读音后的等效字数。"""
    if token.endswith("%"):
        return 3.0 + estimate_number_read_units(token[:-1])
    if ":" in token:
        parts = token.split(":")
        return sum(min(len(p), 2) + 1.0 for p in parts)
    if "." in token:
        parts = token.split(".")
        head = min(len(parts[0]) * 1.4, 5.0)
        tail = sum(len(p) for p in parts[1:])
        return head + len(parts) - 1 + tail
    if "/" in token:
        parts = token.split("/")
        return sum(estimate_number_read_units(p) for p in parts) + 2.0
    n = len(token)
    if n == 1:
        return 1.0
    if n == 2:
        return 2.2
    if n == 3:
        return 3.5
    if n == 4:
        return 4.2
    return min(n * 1.2, 10.0)


def count_hanzi(text: str) -> int:
    return len(CJK_RE.findall(text))


def estimate_read_units(text: str, cfg: SplitConfig, include_trailing_punct: bool = False) -> float:
    """估算一段文本的等效朗读汉字单元（不含末尾切换静音，除非显式指定）。"""
    s = text.strip()
    if not s:
        return 0.0

    units = float(len(CJK_RE.findall(s)))

    for m in NUM_TOKEN_RE.finditer(s):
        units += estimate_number_read_units(m.group(0))

    for _ in EN_WORD_RE.finditer(s):
        units += cfg.en_word_units

    body = s
    if not include_trailing_punct:
        body = body.rstrip("”’」』）)】］]〕》〉\"' ")
        if body.endswith("……") or body.endswith("——"):
            body = body[:-2]
        elif body and body[-1] in cfg.punct_internal_units:
            body = body[:-1]

    i = 0
    n = len(body)
    while i < n:
        two = body[i:i + 2]
        if two in ("……", "——"):
            units += cfg.punct_internal_units[two]
            i += 2
            continue
        ch = body[i]
        if ch in cfg.punct_internal_units:
            if ch in ".,:" and i > 0 and i + 1 < n and body[i - 1].isdigit() and body[i + 1].isdigit():
                i += 1
                continue
            units += cfg.punct_internal_units[ch]
        i += 1

    return units
