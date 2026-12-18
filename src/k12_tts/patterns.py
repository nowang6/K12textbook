from __future__ import annotations

import re
import unicodedata


# ---------------------------------------------------------------------------
# 字符集与正则常量
# ---------------------------------------------------------------------------

CJK_RE = re.compile(r"[\u4e00-\u9fff]")
EN_WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
NUM_TOKEN_RE = re.compile(r"\d+(?:[.:/]\d+)*%?")
_COMBINING_MARK_RE = re.compile(r"[\u0300-\u036f]")


def has_pinyin_tone_mark(s: str) -> bool:
    """是否含带声调符号的拼音字母（兼容 OCR 输出的 caron ǎ / breve ă / tilde ĩ / macron ī 等各种变体）。"""
    return any(
        _COMBINING_MARK_RE.search(unicodedata.normalize("NFD", ch))
        for ch in s
        if ch.isalpha() and ord(ch) > 127
    )


def strip_diacritics(s: str) -> str:
    """去掉字母上的声调符号，便于按无声调音节校验。"""
    return _COMBINING_MARK_RE.sub("", unicodedata.normalize("NFD", s))

OPEN_TO_FAMILY = {
    "（": "round", "(": "round",
    "【": "square", "［": "square", "[": "square", "〔": "square",
    "《": "angle", "〈": "angle",
}
CLOSE_TO_FAMILY = {
    "）": "round", ")": "round",
    "】": "square", "］": "square", "]": "square", "〕": "square",
    "》": "angle", "〉": "angle",
}
QUOTE_OPEN_TO_CLOSE = {"“": "”", "‘": "’", "「": "」", "『": "』"}
CLOSING_ATTACH_CHARS = set("”’」』）)】］]〕》〉\"'")

L1_PUNCT = set("。！？")
L2_PUNCT = set("；：")
L3_PUNCT = set("，")

# 避免把正常词语“一一对应/一一列举”误改为破折号
YIYI_REAL_WORDS = (
    "对应|列举|列出|说明|解答|核对|检查|介绍|展示|呈现|告别|问候|分析|"
    "指出|认出|记录|清点|画出|写下|说出|回答|排查|回复|验证|落实|交代|"
    "过目|比较|对比|品味|辨认|考察|数过|数来|道来|细说|回应|作答|查阅|"
    "印证|对照|确认|登记|点名|查看|审视|品读|梳理|罗列|抬头"
)
YIYI_DASH_RE = re.compile(rf"(?<!周)一一(?!{YIYI_REAL_WORDS})")

# 脚注上标：${ }^{1}$、$^{2}$、$ ^1$、${ }^{(3)}$、${ }^{\mathbb{1}}$ 等（允许一层嵌套花括号）
LATEX_FOOTNOTE_RE = re.compile(
    r"\$\s*(?:\{\s*\}\s*)?\^\s*(?:\{(?:[^{}]|\{[^{}]*\}){0,40}\}|\\[a-zA-Z]+\s*[^$\s]{0,6}|\d{1,3})\s*\$"
)
CIRCLED_NUM_RE = re.compile(r"[①②③④⑤⑥⑦⑧⑨⑩⑪⑫⑬⑭⑮⑯⑰⑱⑲⑳]")

# 行内纯视觉图表引用：如（图 1.1）、(见图 2-3)、(表 3.2)
FIG_REF_INLINE_RE = re.compile(
    r"[（(]\s*(?:见|参见|如图|如)?\s*[图表]\s*\d+(?:[\.\-－—]\d+)*\s*[a-zA-Z]?\s*[）)]"
)
# 独立图题行：图 1.1 xxx
FIG_CAPTION_LINE_RE = re.compile(r"^[图表]\s*\d+(?:[\.\-－—]\d+)+(?:\s|$)")

# 拼音注音括号
PINYIN_PAREN_RE = re.compile(
    r"\s*[（(]\s*[a-zA-Zāáǎàēéěèīíǐìōóǒòūúǔùǖǘǚǜü\s,，·]{1,20}\s*[）)]"
)

# 课后纯生字表行过滤辅助
FUNC_WORDS_RE = re.compile(r"[的了是在有我和你就都而及与这那一个不人中大来上国到说们为子也以]")

# 中文兜底软切连词（仅在无任何标点且超长时使用）
SOFT_CONJ_RE = re.compile(
    r"(但是|然而|不过|而且|并且|因此|所以|因为|如果|虽然|同时|此外|另外|其中|以及|或者|而是|就是|那么|于是)"
)
