from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from .config import SplitConfig
from .pipeline import split_book_for_tts


# ---------------------------------------------------------------------------
# CLI 与统计报告
# ---------------------------------------------------------------------------

def print_report(all_chunks: list[dict], stats: Counter, cfg: SplitConfig, sample_count: int) -> None:
    total = len(all_chunks)
    non_body = ("heading_l1", "heading", "short_label")
    body_zh = [c for c in all_chunks if c["is_zh"] and c["seg_type"] not in non_body + ("label",)]
    headings = [c for c in all_chunks if c["seg_type"] in ("heading_l1", "heading")]
    short_labels = [c for c in all_chunks if c["seg_type"] == "short_label"]
    labels = [c for c in all_chunks if c["seg_type"] == "label"]
    en_chunks = [c for c in all_chunks if not c["is_zh"] and c["seg_type"] not in non_body]

    print("=" * 76)
    print(
        f"切分汇总 | 总片段: {total:,} | 中文正文: {len(body_zh):,} | 标题: {len(headings):,} "
        f"| 标签行: {len(labels):,} | 短标签: {len(short_labels):,} | 英文片段: {len(en_chunks):,}"
    )
    src_hanzi = stats.get("source_hanzi", 0)
    out_hanzi = sum(c["hanzi_count"] for c in all_chunks)
    if src_hanzi:
        print(
            f"汉字保留率: {out_hanzi:,} / {src_hanzi:,} = {out_hanzi / src_hanzi * 100:.2f}%"
            "（未保留部分 = 无法朗读的复杂公式/注音/生字表等，详见预处理统计）"
        )
    print(f"预处理统计: {dict(stats)}")
    print("=" * 76)

    if body_zh:
        hanzis = sorted(c["hanzi_count"] for c in body_zh)
        units = sorted(c["read_units"] for c in body_zh)
        durs = sorted(c["est_duration_s"] for c in body_zh)
        n = len(body_zh)

        def q(arr: list, p: float):
            return arr[min(int(p * n), n - 1)]

        in_35_55_hz = sum(1 for x in hanzis if 35 <= x <= 55) / n * 100
        in_38_52_hz = sum(1 for x in hanzis if 38 <= x <= 52) / n * 100
        in_bounds_u = sum(1 for x in units if cfg.hard_min_units <= x <= cfg.hard_max_units) / n * 100
        in_11_15_s = sum(1 for x in durs if 11.0 <= x <= 15.0) / n * 100
        below_min_u = sum(1 for x in units if x < cfg.hard_min_units) / n * 100
        above_max_u = sum(1 for x in units if x > cfg.hard_max_units) / n * 100

        end_dist = Counter(c["end_level"] for c in body_zh)
        seg_dist = Counter(c["seg_type"] for c in body_zh)

        print(f"[中文正文片段分布] n={n:,}")
        print(f"  汉字数   : avg={sum(hanzis)/n:.1f}, P10={q(hanzis,0.1)}, P25={q(hanzis,0.25)}, P50={q(hanzis,0.5)}, P75={q(hanzis,0.75)}, P90={q(hanzis,0.9)}, P95={q(hanzis,0.95)}, P99={q(hanzis,0.99)}")
        print(f"  等效单元 : avg={sum(units)/n:.1f}, P10={q(units,0.1)}, P25={q(units,0.25)}, P50={q(units,0.5)}, P75={q(units,0.75)}, P90={q(units,0.9)}, P95={q(units,0.95)}, P99={q(units,0.99)}")
        print(f"  预计时长 : avg={sum(durs)/n:.2f}s, P25={q(durs,0.25)}s, P50={q(durs,0.5)}s, P75={q(durs,0.75)}s, P90={q(durs,0.9)}s, P95={q(durs,0.95)}s")
        print(f"  命中区间 : 汉字[35~55]={in_35_55_hz:.1f}% (核心[38~52]={in_38_52_hz:.1f}%) | 单元[{cfg.hard_min_units:g}~{cfg.hard_max_units:g}]={in_bounds_u:.1f}% | 时长[11~15s]={in_11_15_s:.1f}% | <{cfg.hard_min_units:g}u={below_min_u:.1f}% | >{cfg.hard_max_units:g}u={above_max_u:.2f}%")
        print(f"  切点分布 : " + ", ".join(f"{k}={v:,} ({v/n*100:.1f}%)" for k, v in end_dist.most_common()))
        print(f"  类型分布 : " + ", ".join(f"{k}={v:,} ({v/n*100:.1f}%)" for k, v in seg_dist.most_common()))

    if sample_count > 0 and body_zh:
        print("\n" + "-" * 76)
        print("抽样展示（覆盖散文/对话/诗词/科普/列表）:")
        print("-" * 76)
        step = max(1, len(body_zh) // sample_count)
        shown = 0
        for idx in range(0, len(body_zh), step):
            c = body_zh[idx]
            print(
                f"[{c['seg_type']:9s} | {c['end_level']} | {c['hanzi_count']:2d}字 / {c['read_units']:4.1f}u / {c['est_duration_s']:4.1f}s | pause={c['pause_after_ms']}ms] "
                f"{c['text']}"
            )
            shown += 1
            if shown >= sample_count:
                break


def main() -> None:
    parser = argparse.ArgumentParser(description="K12 教材全文有声化（场景 2）TTS 切分工具")
    parser.add_argument("-i", "--input", type=Path, default=Path("raw/textbook.jsonl"), help="输入 jsonl 路径")
    parser.add_argument("-o", "--output", type=Path, default=None, help="输出切分结果 jsonl 路径（不传则仅统计）")
    parser.add_argument("--target-units", type=float, default=SplitConfig.target_units, help="目标等效朗读单元（默认 %(default)s，约 45 汉字 / 13 秒）")
    parser.add_argument("--units-per-sec", type=float, default=SplitConfig.units_per_sec, help="语速换算：单元/秒（默认约 %(default).4f）")
    parser.add_argument("--zh-only", action="store_true", help="跳过纯英文教材")
    parser.add_argument("--math-policy", choices=["skip", "keep"], default="skip", help="残留复杂 LaTeX 公式的处理策略")
    parser.add_argument("--drop-tables", action="store_true", help="跳过 Markdown 表格（默认保留为标签行）")
    parser.add_argument("--drop-captions", action="store_true", help="跳过独立图题行（默认保留）")
    parser.add_argument("--drop-fig-refs", action="store_true", help="剥离行内图表引用，如（图 1.1）（默认保留）")
    parser.add_argument("--drop-en-gloss", action="store_true", help="剥离中文后的英文注释括号（默认保留）")
    parser.add_argument("--no-merge-short-para", action="store_true", help="禁用跨短段合并，严格保留原段落边界")
    parser.add_argument("--sample", type=int, default=20, help="终端打印抽样条数")
    parser.add_argument("--limit-books", type=int, default=0, help="仅处理前 N 本教材用于快速调试（0 表示全量）")
    args = parser.parse_args()

    cfg = SplitConfig(
        target_units=args.target_units,
        units_per_sec=args.units_per_sec,
        skip_pure_en_books=args.zh_only,
        math_policy=args.math_policy,
        merge_short_paragraphs=not args.no_merge_short_para,
        skip_tables=args.drop_tables,
        skip_caption_lines=args.drop_captions,
        strip_inline_fig_refs=args.drop_fig_refs,
        strip_en_gloss_parens=args.drop_en_gloss,
    )

    stats: Counter = Counter()
    all_chunks: list[dict] = []
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
    out_fp = args.output.open("w", encoding="utf-8") if args.output else None

    try:
        with args.input.open("r", encoding="utf-8") as f:
            for b_idx, line in enumerate(f):
                if args.limit_books and b_idx >= args.limit_books:
                    break
                rec = json.loads(line)
                chunks = split_book_for_tts(rec, cfg, stats)
                all_chunks.extend(chunks)
                if out_fp:
                    for c in chunks:
                        out_fp.write(json.dumps(c, ensure_ascii=False) + "\n")
    finally:
        if out_fp:
            out_fp.close()

    print_report(all_chunks, stats, cfg, args.sample)
    if args.output:
        print(f"\n已写出至: {args.output} ({len(all_chunks):,} 条)")


if __name__ == "__main__":
    main()
