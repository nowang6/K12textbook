"""
K12 TTS 片段清洗（流程第二阶段）：只做硬剔除，其余文本原样保留。

输入 split_k12_tts.py 输出的片段 jsonl，产出：
  - 清洗后的片段：schema 与输入完全一致，chunk_idx 保持原值，便于回溯到切分阶段
  - 最终纯文本：每条保留片段一行，格式“序号<TAB>文本”，序号从 000001 起连续编号，
    与清洗后 jsonl 的行号一一对应（--text-no-id 可导出不带序号的版本）
  - 被剔除的片段：原记录 + reject_reason（可能同时命中多条）

硬剔除规则（命中任一条即剔除）：
  R1  纯数字/符号堆      没有任何可朗读的文字（无汉字、无字母，或中文片段里只有零散的 1~2 字母记号）
  R2  乱码字             含 CJK 扩展 A/B 区、兼容区、私用区字符或 U+FFFD 替换符
  R4a 习题操作           含填空占位（（）/ ____）或“连一连/涂色/圈出/画线/照样子”等操作词
  R4b 依赖图示           含“如图/见图/图中/上图/下图/左图/右图/看图”等图示引用

不在本阶段处理的（仅记录，不剔除、不修改）：
  - 软标记：逗号截断、无标点结尾、过短、标题/图注等结构类、连词开头的半句、重复、特殊符号
  - 可修复项：已确认的 OCR 错字（如 末来→未来）、异体字形（如 晩→晚）、不成对引号
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

CJK_RE = re.compile(r"[一-鿿]")
LATIN_WORD_RE = re.compile(r"[A-Za-z]+")
LONG_EN_WORD_RE = re.compile(r"[A-Za-z]{3,}")
# 扩展 A 区 U+3400-4DBF、兼容区 U+F900-FAFF、私用区 U+E000-F8FF、替换符 U+FFFD；扩展 B 区及以上按码点判断
GARBAGE_RE = re.compile(r"[㐀-䶿豈-﫿-�]")
# 注意：Python 的 re 在字符类里不支持 \U00020000 这种 8 位转义，必须用 \u 或 ord() 判断
EXERCISE_RE = re.compile(r"（\s*）|\(\s*\)|_{2,}|连一连|涂一涂|涂色|圈出|圈一圈|画线|照样子")
FIGURE_RE = re.compile(r"图中|上图|下图|右图|左图|看图|如图|见图")

BODY_TYPES = ("body", "list_item", "dialogue", "poetry")
STRUCT_TYPES = ("heading_l1", "heading", "label", "short_label")
STAGES = ("xiaoxue", "chuzhong", "gaozhong")


@dataclass(frozen=True)
class RejectRule:
    code: str
    name: str
    hit: Callable[[dict], bool]


def _is_digits_or_symbols(chunk: dict) -> bool:
    """R1a：完全没有可朗读文字——无汉字且无任何字母（纯数字、算式、符号）。"""
    text = chunk["text"]
    return not CJK_RE.search(text) and not LATIN_WORD_RE.search(text)


def _no_readable_word(chunk: dict) -> bool:
    """R1b：中文片段里没有汉字，也没有 3 个字母以上的英文词（只剩题号、零散字母记号）。"""
    text = chunk["text"]
    return (
        chunk.get("is_zh", False)
        and chunk.get("hanzi_count", 0) == 0
        and not LONG_EN_WORD_RE.search(text)
    )


def _has_garbage_char(chunk: dict) -> bool:
    """R2：含扩展区/兼容区/私用区字符或替换符，TTS 无法读音且几乎都是 OCR 乱码。"""
    text = chunk["text"]
    return bool(GARBAGE_RE.search(text)) or any(ord(ch) >= 0x20000 for ch in text)


def _is_exercise(chunk: dict) -> bool:
    """R4a：填空占位或“连一连/涂色/圈出”等必须动手操作的习题。"""
    return bool(EXERCISE_RE.search(chunk["text"]))


def _depends_on_figure(chunk: dict) -> bool:
    """R4b：内容依赖图示才能理解（如图/下图/右图…），纯朗读无法传达。"""
    return bool(FIGURE_RE.search(chunk["text"]))


HARD_REJECT_RULES: tuple[RejectRule, ...] = (
    RejectRule("R1a", "纯数字/符号堆", _is_digits_or_symbols),
    RejectRule("R1b", "无任何可读词", _no_readable_word),
    RejectRule("R2", "乱码字", _has_garbage_char),
    RejectRule("R4a", "习题操作", _is_exercise),
    RejectRule("R4b", "依赖图示", _depends_on_figure),
)


def active_rules(keep_figure_refs: bool = False) -> tuple[RejectRule, ...]:
    """--keep-figure-refs 时关闭 R4b：只提到“如图 x 所示”的讲解句往往本身可读，是否剔除取决于用途。"""
    if keep_figure_refs:
        return tuple(r for r in HARD_REJECT_RULES if r.code != "R4b")
    return HARD_REJECT_RULES


def reject_reasons(chunk: dict, rules: tuple[RejectRule, ...] = HARD_REJECT_RULES) -> list[str]:
    """返回片段命中的全部硬剔除规则代码；空列表表示保留。"""
    return [rule.code for rule in rules if rule.hit(chunk)]


def iter_records(lines):
    for line in lines:
        if line.strip():
            yield json.loads(line)


def iter_chunks(path: Path):
    with path.open(encoding="utf-8") as source:
        yield from iter_records(source)


def percentage(count: int, total: int) -> float:
    return count / total * 100 if total else 0.0


def percentile(sorted_vals: list, p: float):
    if not sorted_vals:
        return 0
    return sorted_vals[min(int(p * len(sorted_vals)), len(sorted_vals) - 1)]


def summarize(chunks: list[dict]) -> dict:
    """统计一批片段的分布：数量、类型、汉字数分位、切点、时长、学段。"""
    zh_body = [c for c in chunks if c["is_zh"] and c["seg_type"] in BODY_TYPES]
    hz = sorted(c["hanzi_count"] for c in zh_body)
    dur = sorted(c["est_duration_s"] for c in zh_body)
    return {
        "n": len(chunks),
        "hanzi": sum(c["hanzi_count"] for c in chunks),
        "by_type": Counter(c["seg_type"] for c in chunks),
        "by_stage": Counter(c["subset"] for c in chunks),
        "zh_body_n": len(zh_body),
        "zh_body_hanzi_total": sum(hz),
        "hz_p10": percentile(hz, 0.10), "hz_p25": percentile(hz, 0.25), "hz_p50": percentile(hz, 0.50),
        "hz_p75": percentile(hz, 0.75), "hz_p90": percentile(hz, 0.90), "hz_p99": percentile(hz, 0.99),
        "hz_mean": (sum(hz) / len(hz)) if hz else 0,
        "hz_in_35_55": (sum(1 for x in hz if 35 <= x <= 55) / len(hz)) if hz else 0,
        "dur_mean": (sum(dur) / len(dur)) if dur else 0,
        "dur_p25": percentile(dur, 0.25), "dur_p50": percentile(dur, 0.50), "dur_p90": percentile(dur, 0.90),
        "dur_in_11_15": (sum(1 for x in dur if 11 <= x <= 15) / len(dur)) if dur else 0,
        "end_levels": Counter(c["end_level"] for c in zh_body),
        "stage_hz_p50": {
            st: percentile(sorted(c["hanzi_count"] for c in zh_body if c["subset"] == st), 0.50) for st in STAGES
        },
    }


def print_distribution(title: str, s: dict) -> None:
    print(f"[{title}] 片段 {s['n']:,} | 汉字 {s['hanzi']:,}")
    print("  类型: " + ", ".join(f"{k}={v:,}" for k, v in s["by_type"].most_common()))
    print("  学段: " + ", ".join(f"{k}={v:,}" for k, v in sorted(s["by_stage"].items())))
    n = s["zh_body_n"]
    print(
        f"  中文正文 {n:,} 条 | 汉字数 均值 {s['hz_mean']:.1f}, P10={s['hz_p10']}, P25={s['hz_p25']}, "
        f"P50={s['hz_p50']}, P75={s['hz_p75']}, P90={s['hz_p90']}, P99={s['hz_p99']} | [35~55]占 {s['hz_in_35_55']*100:.1f}%"
    )
    print(
        f"  预计时长 均值 {s['dur_mean']:.2f}s, P25={s['dur_p25']}s, P50={s['dur_p50']}s, P90={s['dur_p90']}s | [11~15s]占 {s['dur_in_11_15']*100:.1f}%"
    )
    if n:
        print("  切点: " + ", ".join(f"{k}={v:,}({v/n*100:.1f}%)" for k, v in s["end_levels"].most_common()))
    print("  各学段中文正文中位汉字数: " + ", ".join(f"{k}={v}" for k, v in s["stage_hz_p50"].items()))


def main() -> None:
    parser = argparse.ArgumentParser(description="K12 TTS 片段硬剔除清洗（其余文本原样保留）")
    parser.add_argument("-i", "--input", type=Path, default=Path("out/k12_tts_chunks.jsonl"), help="切分阶段输出的 jsonl")
    parser.add_argument("-o", "--output", type=Path, default=Path("out/k12_tts_chunks_clean.jsonl"), help="清洗后输出")
    parser.add_argument("--rejected", type=Path, default=Path("out/k12_tts_chunks_rejected.jsonl"), help="被剔除片段（带原因）")
    parser.add_argument("--source", type=Path, default=Path("raw/textbook.jsonl"), help="原始语料，仅用于统计总汉字数")
    parser.add_argument("--text-out", default="out/k12_tts_text.txt",
                        help="纯文本导出：每条保留片段一行，格式“序号<TAB>文本”（传空字符串可关闭）")
    parser.add_argument("--text-no-id", action="store_true", help="纯文本不加序号，每行只有文本")
    parser.add_argument("--keep-figure-refs", action="store_true", help="关闭 R4b（依赖图示），保留含“如图/下图/右图…”的片段")
    args = parser.parse_args()
    rules = active_rules(args.keep_figure_refs)

    before_total = 0
    rule_hits: Counter = Counter()
    rule_hits_by_type: dict[str, Counter] = defaultdict(Counter)
    reason_combo: Counter = Counter()
    kept: list[dict] = []
    rejected_hanzi = 0
    kept_hanzi = 0
    kept_by_stage: Counter = Counter()
    rej_by_stage: Counter = Counter()

    for path in (args.output, args.rejected, args.text_out):
        if path:
            Path(path).parent.mkdir(parents=True, exist_ok=True)

    with (
        args.input.open(encoding="utf-8") as source,
        args.output.open("w", encoding="utf-8") as out,
        args.rejected.open("w", encoding="utf-8") as rej,
        (Path(args.text_out).open("w", encoding="utf-8") if args.text_out else nullcontext()) as text_fp,
    ):
        for chunk in iter_records(source):
            before_total += 1
            reasons = reject_reasons(chunk, rules)
            if reasons:
                chunk = dict(chunk)
                chunk["reject_reason"] = reasons
                rej.write(json.dumps(chunk, ensure_ascii=False) + "\n")
                for code in reasons:
                    rule_hits[code] += 1
                    rule_hits_by_type[code][chunk["seg_type"]] += 1
                reason_combo["+".join(reasons)] += 1
                rejected_hanzi += chunk["hanzi_count"]
                rej_by_stage[chunk["subset"]] += 1
            else:
                out.write(json.dumps(chunk, ensure_ascii=False) + "\n")
                if text_fp is not None:
                    line = chunk["text"].replace("\n", " ").replace("\r", " ")
                    text_fp.write((line if args.text_no_id else f"{len(kept) + 1:06d}\t{line}") + "\n")
                kept.append(chunk)
                kept_hanzi += chunk["hanzi_count"]
                kept_by_stage[chunk["subset"]] += 1

    names = {r.code: r.name for r in HARD_REJECT_RULES}
    if args.keep_figure_refs:
        print("已关闭 R4b（依赖图示）")
    n_rej = before_total - len(kept)
    print("=" * 76)
    print(f"输入 {before_total:,} 条 → 剔除 {n_rej:,} 条（{percentage(n_rej, before_total):.2f}%），保留 {len(kept):,} 条")
    print(f"汉字：输入 {kept_hanzi + rejected_hanzi:,} → 保留 {kept_hanzi:,}（清洗阶段仅减少 {rejected_hanzi:,}，占 {percentage(rejected_hanzi, kept_hanzi + rejected_hanzi):.2f}%）")
    if args.source.exists():
        src = sum(len(CJK_RE.findall(book.get("content", ""))) for book in iter_chunks(args.source))
        print(f"相对原始语料的汉字保留率：{kept_hanzi:,} / {src:,} = {percentage(kept_hanzi, src):.2f}%")
    print("-" * 76)
    for code in [r.code for r in rules]:
        types = rule_hits_by_type[code]
        print(f"  {code:4s} {names[code]:8s} {rule_hits[code]:6d} 条 | " + ", ".join(f"{k}={v:,}" for k, v in types.most_common(4)))
    print("  命中组合: " + ", ".join(f"{k}={v:,}" for k, v in reason_combo.most_common()))
    stage_parts = []
    for st in STAGES:
        total_st = rej_by_stage[st] + kept_by_stage[st]
        if total_st:
            stage_parts.append(f"{st}={rej_by_stage[st]:,}/{total_st:,}({rej_by_stage[st] / total_st * 100:.1f}%)")
    print("  按学段剔除: " + ", ".join(stage_parts))
    print("=" * 76)
    print_distribution("清洗后", summarize(kept))
    if text_fp is not None:
        fmt = "每行只有文本" if args.text_no_id else "序号<TAB>文本"
        print(f"\n纯文本: {args.text_out} ({len(kept):,} 行，{fmt})")
    print(f"\n已写出: {args.output} ({len(kept):,} 条) | {args.rejected} ({n_rej:,} 条)")


if __name__ == "__main__":
    sys.exit(main())
