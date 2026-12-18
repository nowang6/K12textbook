from __future__ import annotations

import re

from .config import SplitConfig
from .patterns import (
    CIRCLED_NUM_RE,
    EN_WORD_RE,
    FIG_REF_INLINE_RE,
    FUNC_WORDS_RE,
    LATEX_FOOTNOTE_RE,
    PINYIN_PAREN_RE,
    YIYI_DASH_RE,
    has_pinyin_tone_mark,
    strip_diacritics,
)
from .duration import count_hanzi


# ---------------------------------------------------------------------------
# 预处理与文本归一化
# ---------------------------------------------------------------------------

TEXT_CMD_RE = re.compile(r"\\(?:text|textbf|textit|mathrm|mathbf|operatorname)\s*(?=\{)")
LAYOUT_CMD_RE = re.compile(
    r"\\(?:begin|end)\s*\{[^}]*\}|\\\\|\\hline|\\(?:quad|qquad|centering|hfill|noindent)\b|\\[,;! ]|~|[{}&\s]"
)


def _extract_text_cells(body: str) -> tuple[list[str], list[tuple[int, int]]]:
    """提取 \text{...} 等文字单元（支持单元内部再嵌套花括号，如 \text { 示儿${ }^{1}$ }）。"""
    cells: list[str] = []
    spans: list[tuple[int, int]] = []
    for m in TEXT_CMD_RE.finditer(body):
        i = m.end()  # 指向 '{'
        depth = 0
        j = i
        while j < len(body):
            if body[j] == "{":
                depth += 1
            elif body[j] == "}":
                depth -= 1
                if depth == 0:
                    break
            j += 1
        cells.append(body[i + 1:j])
        spans.append((m.start(), j + 1))
    return cells, spans


def _looks_like_prose_line(line: str) -> bool:
    """判断 $$ 缓冲区里的某一行是否其实是被错位 $$ 吞进来的普通正文。"""
    s = line.strip()
    if not s or "\\" in s or "$" in s or "&" in s:
        return False
    return count_hanzi(s) >= 6


def _clean_latex_cell(cell: str) -> str:
    s = LATEX_FOOTNOTE_RE.sub("", cell)
    s = re.sub(r"\$\s*\^\s*(?:\{\s*\}\s*)?\^\s*\{[^{}]*\}\s*\$", "", s)
    s = re.sub(r"\$\s*[^\$]{0,8}\s*\$", "", s)  # 单元格内残留的孤立行内公式
    s = re.sub(r"\$[^\$]*\\[a-zA-Z]+[^\$]*\$", "", s)  # 残留的公式命令片段
    s = s.replace("{", "").replace("}", "")
    return re.sub(r"\s+", " ", s).strip()


def classify_latex_block(block_lines: list[str]) -> tuple[str, object]:
    """
    判定一个 $$...$$ 块的性质，返回 (kind, payload)：
    - ("resync", lines)   : 缓冲区里混入了大段普通正文，说明 $$ 定界符错位，整批按正文行重新处理
    - ("math",   None)    : 含实质数学内容（运算符/公式命令），按 math_policy 处理
    - ("heading", title)  : 仅 1~2 个短文字单元，是居中排版的课文标题/诗题
    - ("lines",  [str])   : 由 \text{} 文字单元组成的歌谣/词句表，按行还原为正文
    """
    lines = [ln.strip() for ln in block_lines]
    if len(lines) > 60 or any(_looks_like_prose_line(ln) for ln in lines):
        return "resync", [ln for ln in lines if ln]

    body = "\n".join(lines).strip()
    if not body:
        return "math", None

    # 去掉所有文字单元与排版命令后，若还有剩余内容则说明含实质数学公式
    _, spans = _extract_text_cells(body)
    remainder = []
    last = 0
    for st, ed in spans:
        remainder.append(body[last:st])
        last = ed
    remainder.append(body[last:])
    remainder = "".join(remainder)
    remainder = LAYOUT_CMD_RE.sub("", remainder)
    remainder = re.sub(r"\\[a-zA-Z]+", "", remainder)
    if remainder.strip():
        return "math", None

    rows: list[list[str]] = []
    for row in re.split(r"\\\\", body):
        cells, _ = _extract_text_cells(row)
        cells = [_clean_latex_cell(c) for c in cells]
        cells = [c for c in cells if c]
        if cells:
            rows.append(cells)

    if not rows:
        # 没有任何 \text{} 包裹的纯中文块
        plain = re.sub(r"\\(?:begin|end)\s*\{[^}]*\}|\\\\", " ", body)
        plain = plain.replace("{", "").replace("}", "")
        plain = re.sub(r"\s+", " ", plain).strip()
        if not plain:
            return "math", None
        rows = [[plain]]

    all_cells = [c for row in rows for c in row]
    has_tone = any(has_pinyin_tone_mark(c) for c in all_cells)
    has_cjk = any(count_hanzi(c) > 0 for c in all_cells)

    # 拼音对照块：丢弃纯拼音/拉丁单元，只保留中文单元
    if has_cjk and has_tone:
        kept_rows = []
        for row in rows:
            kept = [c for c in row if count_hanzi(c) > 0]
            if kept:
                kept_rows.append(kept)
        rows = kept_rows
        all_cells = [c for row in rows for c in row]

    if not all_cells or not has_cjk:
        # 无中文内容（纯英文/纯符号表）：按表格/公式处理
        return "math", None

    total_cjk = sum(count_hanzi(c) for c in all_cells)
    ends_with_sent_punct = any(re.search(r"[，。！？；,;]$", c) for c in all_cells)
    if len(all_cells) <= 2 and total_cjk <= 20 and not ends_with_sent_punct:
        return "heading", " ".join(all_cells)

    out_lines = []
    for row in rows:
        buf = ""
        for c in row:
            if buf and not re.search(r"[，。！？；：、,.!?;:]$", buf):
                buf += "，"
            buf += c
        if buf:
            out_lines.append(buf)
    if len(out_lines) == 1 and count_hanzi(out_lines[0]) <= 20 and not re.search(r"[。！？]", out_lines[0]):
        return "heading", out_lines[0]
    return "lines", out_lines


LATEX_SYMBOL_MAP: list[tuple[str, str]] = [
    (r"\\text\s*\{([^{}]*)\}", r"\1"), (r"\\mathrm\s*\{([^{}]*)\}", r"\1"),
    (r"\\mathbf\s*\{([^{}]*)\}", r"\1"), (r"\\operatorname\s*\{([^{}]*)\}", r"\1"),
    (r"\\leqslant|\\leq", "≤"), (r"\\geqslant|\\geq", "≥"), (r"\\neq|\\ne", "≠"), (r"\\approx", "≈"),
    (r"\\times", "×"), (r"\\div", "÷"), (r"\\pm", "±"), (r"\\cdot", "·"),
    (r"\\cdots|\\ldots|\\dots", "……"), (r"\\angle", "∠"), (r"\\triangle", "△"),
    (r"\\perp", "⊥"), (r"\\parallel", "∥"), (r"\\sim", "∽"), (r"\\cong", "≌"),
    (r"\\pi", "π"), (r"\\alpha", "α"), (r"\\beta", "β"), (r"\\theta", "θ"), (r"\\lambda", "λ"),
    (r"\\mu", "μ"), (r"\\omega", "ω"), (r"\\Delta", "Δ"), (r"\\Omega", "Ω"),
    (r"\\infty", "∞"), (r"\\because", "∵"), (r"\\therefore", "∴"),
    (r"\\%", "%"), (r"\\circ", "°"), (r"\\prime", "′"),
    (r"\\rightarrow|\\to", "→"), (r"\\leftarrow", "←"), (r"\\leftrightarrow", "↔"),
    (r"\\(?:bigcirc|square|emptyset|Diamond|checkmark|odot)\b", ""),
    (r"\\quad|\\qquad|\\,|\;|\\!|\\ |~", " "),
]
MARKER_ONLY_RE = re.compile(r"^(?:[A-Da-d][\.、．]|[（(]\d{1,2}[)）．.]|\d{1,2}[\.、．])$")
PLACEHOLDER_RE = r"\\(?:bigcirc|square|quad|qquad|circ|emptyset|Diamond|triangle|checkmark|\s|\(|\))+"


def simplify_inline_math(inner: str) -> str | None:
    """
    把一个行内公式内容转成可读文本；无法安全转写（分式/根号/上下标等）时返回 None。
    这样带简单符号的中文句子（如“小于、等于 $90^{\\circ}$ 的角叫锐角”）不会整句被丢弃。
    """
    s = inner.strip()
    if not s:
        return ""
    if re.fullmatch(r"[\d\s.,:%~\-–]+", s):
        return s
    if re.fullmatch(PLACEHOLDER_RE, s):
        return ""
    if re.search(r"\\begin\{(?:array|aligned|gathered|alignedat|matrix|pmatrix|bmatrix|cases|tabular)\}", s):
        # 纯文字排版的 array 环境（自评表、填写栏等）：逐行提取文字单元
        env = re.search(r"\\begin\{[a-zA-Z]+\}", s)
        s = s.replace(env.group(0), "", 1)
        s = re.sub(r"^\s*\{[lcr|:\s]+\}", "", s)
        s = re.sub(r"\\end\{[a-zA-Z]+\}", "", s)
        rows_out: list[str] = []
        for row in re.split(r"\\\\", s):
            cells_out: list[str] = []
            for cell in row.split("&"):
                cell = cell.strip()
                tm = re.fullmatch(r"\\text\s*\{([^{}]*)\}", cell)
                cell = tm.group(1).strip() if tm else cell
                if re.search(r"[\\^_{}]", cell):
                    return None
                if cell:
                    cells_out.append(cell)
            if cells_out:
                rows_out.append("，".join(cells_out))
        return "".join(rows_out)
    for pat, repl in LATEX_SYMBOL_MAP:
        s = re.sub(pat, repl, s)
    # 常见上下标与简单度数
    s = re.sub(r"\^\{?\\?circ\}?", "°", s)
    s = re.sub(r"\^\{?°\}?", "°", s)
    s = re.sub(r"\^\{?2\}?", "²", s)
    s = re.sub(r"\^\{?3\}?", "³", s)
    if re.search(r"[\\^_{}]", s):
        return None
    s = s.replace("\\$", "$")
    return re.sub(r"\s+", " ", s).strip()


def simplify_inline_latex(text: str) -> tuple[str, bool]:
    """
    处理行内 $...$：
    - 脚注上标与圆圈编号先剥离；
    - 简单公式（数字、单位、度数、常用符号）直接转写为可读文本；
    - 其余复杂公式保持原样并返回 has_complex_math=True，交由 math_policy 处理。
    """
    s = LATEX_FOOTNOTE_RE.sub("", text)
    s = CIRCLED_NUM_RE.sub("", s)
    s = s.replace("\\&", "&").replace("\\%", "%").replace("\\$", "$")

    has_complex = False

    def _repl(m: re.Match[str]) -> str:
        nonlocal has_complex
        out = simplify_inline_math(m.group(1))
        if out is None:
            has_complex = True
            return m.group(0)
        return out

    s = re.sub(r"\$([^\$]+)\$", _repl, s)
    if "$" in s:
        # OCR 弄得 $ 不成对：删掉孤立的 $，剩余文本能安全转写就保留整行，而不是丢弃
        fixed = simplify_inline_math(s.replace("$", ""))
        if fixed is None:
            has_complex = True
        else:
            s = fixed
    if re.search(r"\\[a-zA-Z]+", s):
        has_complex = True
    return s, has_complex


def fix_swapped_quotes(s: str) -> str:
    """
    修正方向颠倒的引号对：出现“没有对应左引号的右引号”，且其后第一个引号是左引号时，二者互换。
    正常相邻的两个引语（如 “甲”或 “乙”）右侧引号都有配对，不受影响。
    """
    if "”" not in s or "“" not in s:
        return s
    chars = list(s)
    qpos = [k for k, ch in enumerate(chars) if ch in "“”"]
    is_open = False
    for n_, pos in enumerate(qpos):
        if chars[pos] == "“":
            is_open = True
        else:
            if is_open:
                is_open = False
            elif n_ + 1 < len(qpos) and chars[qpos[n_ + 1]] == "“":
                chars[pos], chars[qpos[n_ + 1]] = "“", "”"
                is_open = False
    return "".join(chars)


def normalize_chinese_punctuation(text: str, cfg: SplitConfig, carry_open: bool = False) -> tuple[str, bool]:
    """
    将 K12 OCR 语料中混杂的全半角标点、引号、括号、破折号、多余空格统一规范化。
    carry_open 表示上一行是否有未闭合的左引号；返回 (规范化文本, 本行结束后是否仍有未闭合引号)。
    """
    s = text
    quote_open = False

    # 0. HTML 标签清理（保留文本）
    s = re.sub(r"</?(?:br|p|u|b|i|em|strong|span|a|th|tr|td|table|sup|sub|font)\b[^>]*>", "", s, flags=re.I)

    # 1. 剥离视觉图表引用、英文术语括号、拼音注音括号
    if cfg.strip_inline_fig_refs:
        s = FIG_REF_INLINE_RE.sub("", s)
    if cfg.strip_en_gloss_parens:
        s = re.sub(
            r"(?<=[\u4e00-\u9fff])\s*[（(]\s*[A-Za-z][A-Za-z0-9\s,\-.'’]{2,60}\s*[）)]",
            "",
            s,
        )
    if cfg.strip_pinyin_parens:
        def _drop_pinyin(m: re.Match[str]) -> str:
            return "" if has_pinyin_tone_mark(m.group(0)) else m.group(0)
        s = PINYIN_PAREN_RE.sub(_drop_pinyin, s)

    # 2. 填空下划线规范为停顿占位
    s = re.sub(r"[＿_]{2,}", "……", s)

    # 3. 省略号规范化
    s = re.sub(r"[·・]{3,}\.?|…+[\.。]*|[\.。]…+|\.{3,}|。。。+", "……", s)
    s = s.replace("…", "……").replace("…………", "……")

    # 4. 破折号规范化（含 OCR 错识）
    s = re.sub(r"[―—]{2,}|[一―—]\s*[―—]|[―—]\s*[一―—]", "——", s)
    s = YIYI_DASH_RE.sub("——", s)

    # 5. 判断是否中文主导句
    cjk_cnt = count_hanzi(s)
    en_cnt = len(EN_WORD_RE.findall(s))
    is_zh_dominant = cjk_cnt >= 2 and (cjk_cnt >= en_cnt)

    if is_zh_dominant:
        # 半角标点转全角（保护数字小数点、时间冒号、千分位逗号、序号）
        s = re.sub(r"(?<=[\u4e00-\u9fff”’」』）)】］\]》])\s*,", "，", s)
        s = re.sub(r",\s*(?=[\u4e00-\u9fff“‘「『（(【［\[《])", "，", s)
        s = re.sub(r"(?<=[\u4e00-\u9fff\d”’」』）)】］\]》])\s*\?", "？", s)
        s = re.sub(r"(?<=[\u4e00-\u9fff\d”’」』）)】］\]》])\s*!", "！", s)
        s = re.sub(r"(?<=[\u4e00-\u9fff\d”’」』）)】］\]》])\s*;", "；", s)
        s = re.sub(r"(?<=[\u4e00-\u9fff”’」』）)】］\]》])\s*:(?!\d)", "：", s)
        s = re.sub(r"(?<=[\u4e00-\u9fff”’」』）)】］\]》])\s*[\.．](?!\d|\.)", "。", s)
        s = re.sub(r"(?<=[\u4e00-\u9fff])\s*(\d+)\s*\.(?=\s|$|[”’）)])", r"\1。", s)
        s = re.sub(r"(?<=[。！？…])[!?]+", lambda mt: "！" if "!" in mt.group(0) else "？", s)

        # 中英文混用括号统一规范配对（圆括号与方括号）
        s = re.sub(r"\(\s*([^()]*[\u4e00-\u9fff][^()]*?)\s*\)", r"（\1）", s)
        s = re.sub(r"（\s*([^（）]*?)\s*\)", r"（\1）", s)
        s = re.sub(r"\(\s*([^（）]*?)\s*）", r"（\1）", s)
        s = re.sub(r"（\s*([^（）]*?)\s*）", r"（\1）", s)
        s = re.sub(r"[\[［]\s*([^\[\]［］]*[\u4e00-\u9fff][^\[\]［］]*?)\s*[\]］]", r"[\1]", s)
        s = re.sub(r"\(\s*([^()（）]*?)\s*）", r"（\1）", s)
        s = re.sub(r"（\s*([^()（）]*?)\s*\)", r"（\1）", s)

        # 引号修正（带跨行状态）：逐行注音/硬断行的课本里，引号常跨行，且右引号会被 OCR 认成 “ 或半角 "
        s = fix_swapped_quotes(s)   # OCR 颠倒的引号对（如 ”文景之治“）
        quote_open = carry_open
        if '"' in s or "“" in s:
            out_chars: list[str] = []
            chars = list(s)
            for idx, ch in enumerate(chars):
                prev = next((c for c in reversed(out_chars) if not c.isspace()), "")
                if ch == "“":
                    if quote_open and prev and prev in "。！？…—；，、,.!?;":
                        quote_open = False            # 误认成左引号的右引号
                        out_chars.append("”")
                    else:
                        quote_open = True
                        out_chars.append(ch)
                elif ch == "”":
                    quote_open = False
                    out_chars.append(ch)
                elif ch == '"':
                    if quote_open or (prev and prev in "。！？…,.!?;"):
                        quote_open = False
                        out_chars.append("”")
                    else:
                        quote_open = True
                        out_chars.append("“")
                else:
                    out_chars.append(ch)
            s = "".join(out_chars)
        elif "”" in s and carry_open:
            quote_open = s.count("“") > s.count("”")
        # 清理中文与标点/汉字之间的 OCR 多余空格
        s = re.sub(r"\s*([，。！？；：、（）《》【】“”‘’——……])\s*", r"\1", s)
        s = re.sub(r"(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])", "", s)
        s = re.sub(r"(?<=[。！？…])[，、；：,;:]+", "", s)   # 句末标点后多余的逗号（OCR 残留）
        s = re.sub(r"，{2,}", "，", s)
        s = re.sub(r"。{2,}", "。", s)
        s = re.sub(r"^[，、；：]+", "", s)
    else:
        s = re.sub(r"\s+", " ", s)

    # 行首孤立的残缺标点（OCR 丢失题号后留下的 “. ” 等）
    s = re.sub(r"^[，、；：·？?!。！\.．）)】》”’」』\s]+(?=[A-Za-z一-鿿“‘])", "", s)
    s = re.sub(r"[ \t\u3000]{2,}", " ", s)

    # 行尾已是句末标点却仍未闭合引号：说明右引号在 OCR 中丢失，状态不复带到下一行
    if quote_open and re.search(r"[。！？…\.][”’）)]*$", s):
        quote_open = False
    return s.strip(), (quote_open if is_zh_dominant else False)


def is_vocab_char_list(line: str) -> bool:
    """判断是否为课后无标点生字表（如“盐薄屹昂鼎沸贯浩崩震霎余”）。"""
    s = line.strip()
    if not s or len(s) < 6 or len(s) > 40:
        return False
    if re.search(r"[，。！？；：、,.?!;:\dA-Za-z“”\"（）()]", s):
        return False
    cjk = count_hanzi(s)
    if cjk != len(s):
        return False
    if not FUNC_WORDS_RE.search(s) and len(set(s)) / cjk >= 0.85:
        return True
    return False


def looks_like_poetry_line(line: str) -> bool:
    """启发式判断单行是否像古诗词/歌词行（5~18 汉字，常见标点或齐言诗句）。"""
    s = line.strip()
    cjk = count_hanzi(s)
    if cjk < 4 or cjk > 20:
        return False
    if len(EN_WORD_RE.findall(s)) > 0 or re.search(r"^\d+[\.、）)]", s):
        return False
    # 含完整诗句标点，或为齐言 5/7 字诗句
    if re.search(r"[，。！？；]$", s) or cjk in (5, 7, 10, 14):
        return True
    return False


# 拼音注音行识别：带声调字母直接判定；不带声调的需全部为合法音节且下一行为中文
_PINYIN_SYL_RE = re.compile(
    r"(?:(?:zh|ch|sh|[bpmfdtnlgkhjqxrzcsyw])?"
    r"(?:iang|iong|uang|uai|ian|iao|iou|uan|uei|uen|ueng|ng|ai|ei|ao|ou|an|en|ang|eng|er|ia|ie|iu|in|ing|ua|uo|ui|un|ve|ue|van|vn|ong|a|o|e|i|u|v))[1-5]?"
)


def is_pinyin_annotation(s: str, next_line: str) -> bool:
    """判断整行是否为紧邻汉字行上方的拼音注音（低年级教材逐行注音）。"""
    if not s or not re.fullmatch(r"[\sA-Za-z0-9]+", strip_diacritics(s)):
        return False
    toks = s.split()
    if len(toks) < 2:
        return False
    if has_pinyin_tone_mark(s):
        return True   # 带声调字母的纯拉丁行：一定是拼音（连写音节如 fènghuáng 可以较长）
    if any(len(t) > 7 for t in toks):
        return False
    if not next_line or count_hanzi(next_line) * 2 < len(next_line):
        return False
    return all(_PINYIN_SYL_RE.fullmatch(strip_diacritics(t)) for t in toks)



# 行尾无法结句的成分（“的/地/得/和/但是/因为…”）：出现即说明该行是被 OCR 硬断行的半句
ZH_LINE_END_CONT_RE = re.compile(
    r"(?:[地的得和与及而或并在是把被将向从给让使于且之到对靠没不很太最更还也都就才又便却即则已无如若虽]"
    r"|但是|而且|因为|所以|如果|虽然|可是|然后|于是|不过|并且|或者|以及|例如|比如|包括|即使|尽管|无论|只要|只有|除非|既然"
    r"|然而|因而|从而|不仅|不但|况且|何况|总之|另外|此外|同时|就是|接着|那么|这时|那时|当时|进而|尤其|特别是)$"
)
ZH_LINE_START_CONT_RE = re.compile(
    r"^(?:而|并|且|却|即|则|便|但是|而且|因为|所以|如果|虽然|可是|然后|于是|不过|并且|或者|以及|然而|因而|从而|不仅|接着|那么|这时|那时|进而)"
)
EN_LINE_END_CONT_RE = re.compile(
    r"(?:[,;:]|(?i:\b(?:the|a|an|and|or|but|if|of|to|in|on|at|for|with|by|from|as|is|are|was|were|be|been|being|that|this|these|those|it|its|he|she|they|we|you|i|my|your|his|her|their|our|not|no|very|so|because|while|when|who|which|what|how|where|why|do|does|did|can|could|will|would|should|may|might|must|have|has|had|there|here|than|then|also|into|about|after|before|over|under|up|down|out|such|some|any|all|both|each|more|most|other|only|just|too|again|still|even|yet|although|though|unless|until|since|please|let|like)))\s*$"
)


def is_certain_wrap(cur: str, nxt: str, is_zh: bool) -> bool:
    """判断 cur 是否确凿为被 OCR 硬断行的半句（其内容必然续接到下一行 nxt）。"""
    if ends_with_sentence_punct(cur, is_zh):
        return False
    if is_zh:
        if re.search(r"[，、；—…]$", cur):
            return True
        if ZH_LINE_END_CONT_RE.search(cur):
            return not (cur.endswith("地") and count_hanzi(cur) < 8)
        if ZH_LINE_START_CONT_RE.match(nxt):
            return True
        # 逐行注音/固定栏宽的课文：行较长、句内已有逗号顿号却无句末标点，说明是折行的半句
        # （图注、词条等标签行通常很短，不会命中）
        if count_hanzi(cur) >= 16 and re.search(r"[，、；]", cur):
            return True
        return False
    return bool(EN_LINE_END_CONT_RE.search(cur))


def ends_with_sentence_punct(text: str, is_zh: bool) -> bool:
    if is_zh:
        return bool(re.search(r"[。！？；…!?][”’」』）)】\]》〉]*$", text))
    return bool(re.search(r"[.!?;][\"'\)\]]*$", text))
