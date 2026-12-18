from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

from .config import SplitConfig
from .patterns import EN_WORD_RE, FIG_CAPTION_LINE_RE
from .duration import count_hanzi, estimate_read_units
from .normalize import (
    MARKER_ONLY_RE,
    classify_latex_block,
    ends_with_sentence_punct,
    is_certain_wrap,
    is_pinyin_annotation,
    is_vocab_char_list,
    looks_like_poetry_line,
    normalize_chinese_punctuation,
    simplify_inline_latex,
)


# ---------------------------------------------------------------------------
# 块级解析：把整本教材的 Markdown 切为带语义类型与边界保护的自然块
# ---------------------------------------------------------------------------

@dataclass
class DocBlock:
    seg_type: str      # heading_l1 / heading / body / label / short_label / poetry / dialogue / list_item / boundary
    text: str
    is_zh: bool = True
    can_merge_next: bool = False  # 是否允许在 DP 中与同类型的下一短块柔和合并
    boundary: str = "para"        # para: 段落边界（有句末标点）; label: 标签行边界（无句末标点）


def parse_book_to_blocks(content: str, cfg: SplitConfig, stats: Counter) -> list[DocBlock]:
    content = re.sub(r"</?br\s*/?>", "\n", content, flags=re.I)
    raw_lines = content.split("\n")

    # 1. 过滤非朗读结构并显式插入 boundary 硬隔离，杜绝跨公式/跨表格粘连
    stage1: list[tuple[str, str]] = []
    in_math_block = False
    math_buf: list[str] = []
    quote_open = False          # 跨行引号状态

    def push_boundary() -> None:
        nonlocal quote_open
        quote_open = False
        if stage1 and stage1[-1][0] != "boundary":
            stage1.append(("boundary", ""))

    def feed(s: str) -> None:
        """把一行“普通文本”送入流水线（空行、表格、标题、正文分类）。"""
        nonlocal quote_open
        if not s:
            quote_open = False
            stage1.append(("blank", ""))
            return

        # Markdown 表格
        if re.match(r"^\|.*\|$", s):
            stats["table_lines_skipped" if cfg.skip_tables else "table_lines_kept"] += 1
            if cfg.skip_tables:
                push_boundary()
                return
            cells = [c.strip() for c in s.strip("|").split("|") if c.strip() and not re.fullmatch(r"[:\-]+", c.strip())]
            if not cells:
                return
            # 表格行还原为“单元格，单元格”的标签行（无句末标点，只与相邻表格行合并），再走正常清洗流程
            s = "，".join(cells)

        # Markdown 标题
        hm = re.match(r"^(#{1,6})\s+(.*)$", s)
        if hm:
            quote_open = False
            level = len(hm.group(1))
            title = hm.group(2).strip()
            title, has_math = simplify_inline_latex(title)
            if has_math and cfg.math_policy == "skip":
                stats["math_lines_skipped"] += 1
                push_boundary()
                return
            title, _ = normalize_chinese_punctuation(title, cfg)
            if title:
                if estimate_read_units(title, cfg) > cfg.soft_max_units:
                    # 过长的“标题”实为被解析器误判成标题的习题指令段，按正文切分
                    stats["long_headings_as_body"] += 1
                    stage1.append(("raw_line", title))
                else:
                    kind = "heading_l1" if level == 1 else "heading"
                    stage1.append((kind, title))
            return

        # 独立图题行
        if cfg.skip_caption_lines and FIG_CAPTION_LINE_RE.match(s):
            stats["fig_captions_skipped"] += 1
            push_boundary()
            return

        # 定界符丢失后散落的 LaTeX 行（如 \left\{\begin{array}{l}、以 \\ 结尾的表格行）
        if "$" not in s and re.search(r"\\(?:begin|end|left|right|hline|text|frac|sqrt|quad|qquad|angle|prime|circ|mathrm|mathbf|odot|times|cdot|triangle|perp|parallel|approx|overrightarrow|vec|alpha|beta|theta|pi|Delta|Omega|sin|cos|tan|log|ln|sum|int|infty|cap|cup|cdots|ldots|dots|leq|geq|neq|sim|cong)\b|\\\\\s*$", s):
            kind, payload = classify_latex_block([s])
            if kind in ("heading", "lines"):
                for ln in (payload if isinstance(payload, list) else [payload]):
                    feed(ln)
                return
            stats["stray_latex_lines_skipped"] += 1
            push_boundary()
            return

        if "$" not in s and re.search(r"\\\\(?=\s*[^\s])", s):
            # 文本行中间夹带的 LaTeX 换行符（多作者署名等）：当作分隔符
            s = re.sub(r"\s*\\\\\s*", "，", s)

        # 行内 LaTeX 简化
        s, has_complex_math = simplify_inline_latex(s)
        if has_complex_math:
            stats["lines_with_inline_math"] += 1
            if cfg.math_policy == "skip":
                stats["math_lines_skipped"] += 1
                push_boundary()
                return

        # 填空题过滤（可选）
        if cfg.skip_blank_fill_lines and re.search(r"_{2,}|＿{2,}|\(\s*\)|（\s*）", s):
            stats["blank_fill_skipped"] += 1
            push_boundary()
            return

        s, quote_open = normalize_chinese_punctuation(s, cfg, carry_open=quote_open)
        if not s:
            return

        # 课后纯生字表
        if is_vocab_char_list(s):
            stats["vocab_lines_skipped"] += 1
            push_boundary()
            return

        # 课文末尾版权/出处说明（如“本文作者...”“选自《...”）：独立成段，不并入正文末句
        if re.match(r"^(?:本文作者|选自《|本文选自|本课选自|资料袋$|阅读链接$)", s):
            push_boundary()
            stage1.append(("raw_line", s))
            push_boundary()
            return

        # 分类：大题列表 / 小题列表 / 对话 / 普通行
        if re.match(r"^(?:\d+[\.、]|例\s*\d+\b)", s):
            stage1.append(("list_major", s))
        elif re.match(r"^(?:[\(（]\d+[\)）]|[A-D][\.、]|[-*•]\s)", s):
            stage1.append(("list_sub", s))
        elif s.startswith("“") or re.match(r"^[\u4e00-\u9fff]{1,8}(?:说|问|答|叫|喊|笑|回答|问道|说道|接着说|接下去说)：", s):
            stage1.append(("dialogue", s))
        else:
            stage1.append(("raw_line", s))

    def flush_math_block(buf: list[str]) -> None:
        kind, payload = classify_latex_block(buf)
        if kind == "resync":
            # $$ 定界符错位：缓冲区里是被吞进来的正文，重新走一遍状态机
            stats["math_blocks_resynced"] += 1
            run_lines(payload)
        elif kind == "heading":
            stats["latex_title_recovered"] += 1
            title, _ = normalize_chinese_punctuation(str(payload), cfg)
            if title:
                stage1.append(("heading", title))
        elif kind == "lines":
            stats["latex_text_lines_recovered"] += len(payload)
            for ln in payload:
                feed(ln)
        else:
            stats["math_blocks_skipped"] += 1
            push_boundary()
            if cfg.math_policy == "keep" and any(ln.strip() for ln in buf):
                stage1.append(("raw_line", " ".join(ln for ln in buf if ln.strip())))
                push_boundary()

    def _next_nonempty(lines: list[str], k: int) -> str:
        for k2 in range(k + 1, len(lines)):
            if lines[k2].strip():
                return lines[k2].strip()
        return ""

    def _split_inline_open(s: str) -> tuple[str, str]:
        """行内公式在行尾被换行截断时，定位未配对的起始 $。"""
        idx = s.rfind("$")
        return s[:idx], s[idx + 1:]

    def run_lines(lines: list[str]) -> None:
        """
        $$...$$ 状态机：兼容“结束符与内容同行”“单行块”“定界符错位”三种 OCR 形态；
        同时处理被换行截断的跨行行内公式 $...$，避免公式行散落成正文。
        """
        nonlocal in_math_block, math_buf
        pending: list[str] = []
        k = 0
        n_lines = len(lines)
        while k < n_lines or pending:
            if pending:
                s = pending.pop()
            else:
                s = lines[k].strip()
                k += 1
            if in_math_block:
                if s == "$$":
                    in_math_block = False
                    flush_math_block(math_buf)
                elif s.endswith("$$") and len(s) > 2:
                    math_buf.append(s[:-2])
                    in_math_block = False
                    flush_math_block(math_buf)
                else:
                    math_buf.append(s)
                continue

            if not s.startswith("$$") and is_pinyin_annotation(re.sub(r"^#{1,6}\s+", "", s), _next_nonempty(lines, k) if not pending else ""):
                stats["pinyin_lines_skipped"] += 1
                continue

            if s == "$$":
                in_math_block = True
                math_buf = []
            elif s.startswith("$$") and s.endswith("$$") and len(s) > 4:
                flush_math_block([s[2:-2]])
            elif s.startswith("$$"):
                in_math_block = True
                math_buf = [s[2:]] if len(s) > 2 else []
            elif "$$" in s:
                feed(s.replace("$$", " "))  # 正文里夹带的孤立排版残留
            elif (
                s.endswith("$") and s.count("$") % 2 == 1
                and re.search(r"\\|\$", _next_nonempty(lines, k))
            ):
                # 跨行行内公式：行尾恰好是未配对的起始 $，且下一行确为 LaTeX/公式行，向后收集到闭合 $ 为止
                before, head = _split_inline_open(s)
                if before.strip():
                    feed(before)
                buf = [head]
                rest = ""
                closed = False
                while k < n_lines and len(buf) <= 8:
                    t = lines[k].strip()
                    k += 1
                    if "$" in t:
                        j = t.index("$")
                        buf.append(t[:j])
                        rest = t[j + 1:].strip()
                        closed = True
                        break
                    buf.append(t)
                if closed:
                    flush_math_block(buf)
                    if rest:
                        pending.append(rest)
                else:
                    # 迟迟未闭合：按定界符错位处理，缓冲内容还原为正文行
                    stats["math_blocks_resynced"] += 1
                    for t in buf:
                        feed(t)
            else:
                feed(s)
        if in_math_block and math_buf:
            # 未闭合的 $$ 块（文档结尾截断）：按普通公式块收尾
            in_math_block = False
            flush_math_block(math_buf)
            math_buf = []

    run_lines(raw_lines)

    # 2. 硬断行拼接 + 诗歌块识别 + 块组装
    # OCR 把行尾标点挤到下一行行首（如“…墟隙” / “。所以, …”）：归还给上一行
    for idx in range(1, len(stage1)):
        kind, text = stage1[idx]
        if kind != "raw_line" or not text:
            continue
        mt = re.match(r"^([。！？；，、：,.!?;]+)", text)
        if not mt:
            continue
        pkind, ptext = stage1[idx - 1]
        if pkind == "raw_line" and ptext and not re.search(r"[。！？；，、：,.!?;…]$", ptext):
            stage1[idx - 1] = (pkind, ptext + mt.group(1))
        stage1[idx] = (kind, text[mt.end():])
    stage1 = [item for item in stage1 if item[1] or item[0] in ("blank", "boundary")]

    blocks: list[DocBlock] = []
    i = 0
    n = len(stage1)

    def _merge_marker_only(idx: int, text: str) -> tuple[str, int]:
        """纯题号/选项标号行（如“(11)”“B.”）与紧随其后的正文行合并为同一题，返回 (合并文本, 额外消耗行数)。"""
        if not MARKER_ONLY_RE.fullmatch(text):
            return text, 0
        if (
            idx + 1 < n
            and stage1[idx + 1][0] in ("raw_line", "list_sub")
            and stage1[idx + 1][1]
            and not MARKER_ONLY_RE.fullmatch(stage1[idx + 1][1])
        ):
            nxt = stage1[idx + 1][1]
            sep = "" if (count_hanzi(nxt) or nxt[0] in "（(“「") else " "
            return text + sep + nxt, 1
        return text, 0

    while i < n:
        kind, text = stage1[i]
        if kind == "blank":
            i += 1
            continue

        if kind == "boundary":
            if blocks and blocks[-1].seg_type != "boundary":
                blocks.append(DocBlock(seg_type="boundary", text="", is_zh=True, can_merge_next=False))
            i += 1
            continue

        if kind in ("heading_l1", "heading"):
            if cfg.keep_headings:
                is_zh = count_hanzi(text) >= max(1, len(EN_WORD_RE.findall(text)))
                blocks.append(DocBlock(seg_type=kind, text=text, is_zh=is_zh, can_merge_next=False))
            else:
                blocks.append(DocBlock(seg_type="boundary", text="", is_zh=True, can_merge_next=False))
            i += 1
            continue

        if kind == "list_major":
            # 新大题作为独立起点：先插 boundary 不并入上一题末尾，也不跨题吞下一大题
            if blocks and blocks[-1].seg_type != "boundary":
                blocks.append(DocBlock(seg_type="boundary", text="", is_zh=True, can_merge_next=False))
            text, consumed = _merge_marker_only(i, text)
            is_zh = count_hanzi(text) >= max(1, len(EN_WORD_RE.findall(text)))
            blocks.append(DocBlock(seg_type="list_item", text=text, is_zh=is_zh, can_merge_next=False))
            i += 1 + consumed
            continue

        if kind == "list_sub":
            text, consumed = _merge_marker_only(i, text)
            is_zh = count_hanzi(text) >= max(1, len(EN_WORD_RE.findall(text)))
            can_merge = cfg.merge_short_paragraphs and ends_with_sentence_punct(text, is_zh)
            blocks.append(DocBlock(seg_type="list_item", text=text, is_zh=is_zh, can_merge_next=can_merge))
            i += 1 + consumed
            continue

        if kind == "dialogue":
            is_zh = count_hanzi(text) >= max(1, len(EN_WORD_RE.findall(text)))
            can_merge = cfg.merge_short_paragraphs and ends_with_sentence_punct(text, is_zh)
            blocks.append(DocBlock(seg_type="dialogue", text=text, is_zh=is_zh, can_merge_next=can_merge))
            i += 1
            continue

        # kind == "raw_line"
        # 检测连续短行诗歌/歌词块（>=3 行均符合短诗行特征）
        if looks_like_poetry_line(text):
            j = i + 1
            while j < n and stage1[j][0] == "raw_line" and looks_like_poetry_line(stage1[j][1]):
                j += 1
            if j - i >= 3:
                parts: list[str] = []
                for k in range(i, j):
                    ln = stage1[k][1]
                    if parts and not re.search(r"[，。！？；：、…—”’」』）)]$", parts[-1]):
                        prev_len = count_hanzi(parts[-1])
                        cur_len = count_hanzi(ln)
                        if prev_len in (5, 7) and cur_len in (5, 7):
                            parts[-1] += "，"
                    parts.append(ln)
                poem_text = "".join(parts)
                blocks.append(DocBlock(seg_type="poetry", text=poem_text, is_zh=True, can_merge_next=False))
                i = j
                continue

        # 普通正文行：只拼接“确凿的 OCR 硬断行”
        # 行尾无句末标点但也不满足续接条件的行（图注、词条、界面名称、作者署名等）一律视为独立标签行，
        # 绝不与正文句粘连——这是此前“图注 + 正文段落”被拼成超长无标点整块的根因。
        cur = text
        j = i + 1
        while j < n and stage1[j][0] == "raw_line":
            nxt = stage1[j][1]
            cur_is_zh = count_hanzi(cur) >= max(1, len(EN_WORD_RE.findall(cur)))
            nxt_is_zh = count_hanzi(nxt) >= max(1, len(EN_WORD_RE.findall(nxt)))
            if cur_is_zh != nxt_is_zh:
                break
            if is_certain_wrap(cur, nxt, cur_is_zh):
                cur = cur + ("" if cur_is_zh else " ") + nxt
                j += 1
                continue
            break

        is_zh = count_hanzi(cur) >= max(1, len(EN_WORD_RE.findall(cur)))
        has_sent_punct = ends_with_sentence_punct(cur, is_zh)
        mergeable = cfg.merge_short_paragraphs
        if not has_sent_punct and not re.search(r"[，。！？；：,.!?;:]", cur) and (
            (is_zh and count_hanzi(cur) <= 8) or (not is_zh and len(EN_WORD_RE.findall(cur)) <= 2)
        ):
            # 独立短标签/词曲作者/音乐速度记号/图片短标/英文单词
            blocks.append(DocBlock(seg_type="short_label", text=cur, is_zh=is_zh, can_merge_next=False))
        elif has_sent_punct or (is_zh and re.search(r"[。！？…]", cur)) or (not is_zh and re.search(r"[.!?]", cur)):
            blocks.append(DocBlock(seg_type="body", text=cur, is_zh=is_zh, can_merge_next=mergeable, boundary="para"))
        else:
            # 无句末标点的标签行：只允许与相邻同类标签行合并，绝不并入正文句
            blocks.append(DocBlock(seg_type="label", text=cur, is_zh=is_zh, can_merge_next=mergeable, boundary="label"))
        i = j

    return blocks
