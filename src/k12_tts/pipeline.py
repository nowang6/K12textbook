from __future__ import annotations

import re
from collections import Counter

from .config import SplitConfig
from .patterns import EN_WORD_RE
from .duration import count_hanzi, estimate_read_units
from .normalize import MARKER_ONLY_RE
from .parser import parse_book_to_blocks
from .segment import AtomUnit, decompose_to_atoms, pack_atoms_dp


# ---------------------------------------------------------------------------
# 整书切分入口
# ---------------------------------------------------------------------------

def recommend_pause_ms(seg_type: str, end_level: str, boundary: str, cfg: SplitConfig) -> int:
    if seg_type == "heading_l1":
        return cfg.pause_heading_l1_ms
    if seg_type == "heading":
        return cfg.pause_heading_ms
    if seg_type == "short_label":
        return 600
    if boundary == "label" or seg_type == "label":
        return 400
    if boundary == "para" and end_level == "L1":
        return cfg.pause_para_end_ms
    return {
        "L1": cfg.pause_l1_ms,
        "L2": cfg.pause_l2_ms,
        "L3": cfg.pause_l3_ms,
        "L4": cfg.pause_l4_ms,
    }.get(end_level, cfg.pause_l1_ms)


def split_book_for_tts(record: dict, cfg: SplitConfig, stats: Counter) -> list[dict]:
    content = record.get("content", "")
    if cfg.skip_pure_en_books:
        cjk = count_hanzi(content)
        en = len(EN_WORD_RE.findall(content))
        if en > cjk * 2:
            stats["pure_en_books_skipped"] += 1
            return []

    stats["source_hanzi"] += count_hanzi(content)
    blocks = parse_book_to_blocks(content, cfg, stats)
    chunks: list[dict] = []
    book_id = record.get("id", "")
    subset = record.get("subset", "")

    i = 0
    nb = len(blocks)
    while i < nb:
        blk = blocks[i]
        if blk.seg_type == "boundary":
            i += 1
            continue

        if blk.seg_type in ("heading_l1", "heading", "short_label"):
            units = estimate_read_units(blk.text, cfg)
            chunks.append({
                "book_id": book_id,
                "subset": subset,
                "chunk_idx": len(chunks),
                "seg_type": blk.seg_type,
                "is_zh": blk.is_zh,
                "text": blk.text,
                "hanzi_count": count_hanzi(blk.text),
                "read_units": round(units, 1),
                "est_duration_s": round(units / cfg.units_per_sec, 2),
                "end_level": "L0_label" if blk.seg_type == "short_label" else "L0_heading",
                "boundary": "none",
                "pause_after_ms": recommend_pause_ms(blk.seg_type, "L1", "", cfg),
            })
            i += 1
            continue

        # 收集同类型且允许跨短段合并的连续块，统一送入 DP 打包
        group_blocks = [blk]
        j = i + 1
        if cfg.merge_short_paragraphs and blk.can_merge_next:
            while (
                j < nb
                and blocks[j].seg_type == blk.seg_type
                and blocks[j].is_zh == blk.is_zh
            ):
                group_blocks.append(blocks[j])
                if not blocks[j].can_merge_next:
                    j += 1
                    break
                j += 1

        group_atoms: list[AtomUnit] = []
        for g in group_blocks:
            group_atoms.extend(decompose_to_atoms(g.text, g.is_zh, cfg, boundary=g.boundary))

        packed = pack_atoms_dp(group_atoms, blk.is_zh, cfg)
        for seg_text, end_lvl, boundary in packed:
            if not seg_text:
                continue
            units = estimate_read_units(seg_text, cfg)
            chunks.append({
                "book_id": book_id,
                "subset": subset,
                "chunk_idx": len(chunks),
                "seg_type": blk.seg_type,
                "is_zh": blk.is_zh,
                "text": seg_text,
                "hanzi_count": count_hanzi(seg_text),
                "read_units": round(units, 1),
                "est_duration_s": round(units / cfg.units_per_sec, 2),
                "end_level": end_lvl,
                "boundary": boundary or "none",
                "pause_after_ms": recommend_pause_ms(blk.seg_type, end_lvl, boundary or "", cfg),
            })

        i = j

    # 纯标点/括号的空片段（如只剩“（）”“.”的填空占位）没有任何可朗读字符，直接剔除
    kept: list[dict] = []
    for c in chunks:
        if not re.search(r"\w", c["text"]) or MARKER_ONLY_RE.fullmatch(c["text"].strip()):
            stats["punct_only_chunks_dropped"] += 1
            continue
        c["chunk_idx"] = len(kept)
        kept.append(c)
    return kept
