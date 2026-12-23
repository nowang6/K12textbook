from __future__ import annotations

from dataclasses import dataclass, field


# ---------------------------------------------------------------------------
# 配置参数
# ---------------------------------------------------------------------------

@dataclass
class SplitConfig:
    # 目标长度（以“等效朗读单元”计：45 汉字 + 约 4.5 停顿单元 ≈ 49.5 单元，目标时长 13 秒）
    target_units: float = 49.5
    soft_min_units: float = 41.0
    soft_max_units: float = 57.0
    hard_min_units: float = 30.0
    hard_max_units: float = 65.0

    # 语速换算：等效朗读单元 / 秒
    units_per_sec: float = target_units / 13.0

    # 句内标点停顿折算（段内停顿计入读长，句末切换停顿计入 pause_after_ms）
    en_word_units: float = 1.8
    punct_internal_units: dict[str, float] = field(default_factory=lambda: {
        "，": 0.9, "、": 0.6, "：": 0.9, "——": 1.0,
        "；": 1.3,
        "。": 1.8, "！": 1.8, "？": 1.8, "……": 1.8,
        ",": 0.8, ";": 1.2, ":": 0.8, ".": 1.6, "!": 1.6, "?": 1.6,
    })

    # DP 代价惩罚权重
    penalty_soft_out: float = 100.0       # 落在 [hard_min, soft_min) 或 (soft_max, hard_max]
    penalty_hard_under: float = 650.0     # 低于 hard_min（仅无可合并单元时触发）
    penalty_cut_l1: float = 0.0           # 切在句末标点（。！？……）
    penalty_cut_l2: float = 55.0          # 切在强子句标点（；：——）
    penalty_cut_l3: float = 150.0         # 切在逗号（，）
    penalty_cut_l4: float = 500.0         # 兜底硬切 / 顿号切
    penalty_cross_para: float = 40.0      # 短段跨段合并的轻微代价（保段优先，过短才合）
    penalty_cross_label: float = 300.0    # 标签行之间合并的代价（标签偏短时才合并，较长的各自成段）
    forbid_cross_l1_to_weak: bool = True  # 硬禁止：段内已含完整 L1 句末，却截在下一句的 L2/L3 弱标点

    # 推荐尾停顿时长（毫秒）
    pause_heading_l1_ms: int = 1000
    pause_heading_ms: int = 800
    pause_para_end_ms: int = 650
    pause_l1_ms: int = 450
    pause_l2_ms: int = 320
    pause_l3_ms: int = 220
    pause_l4_ms: int = 100

    # 文本处理开关（场景 2：全文有声化）
    keep_headings: bool = True
    merge_short_paragraphs: bool = True   # 允许相邻带标点的短正文/短对话/短列表段在 DP 中按需合并
    strip_inline_fig_refs: bool = False   # 剥离行内图表引用 (图 1.1)（默认保留，符合“不丢文本”）
    skip_caption_lines: bool = False      # 跳过独立图题行“图 1.1 xxx”（默认保留为标签行）
    strip_en_gloss_parens: bool = False   # 剥离中文后的英文术语注释括号，如 (quadratic radical)（默认保留）
    strip_pinyin_parens: bool = True      # 剥离拼音注音括号，如 (chàng)（注音无法朗读，属标注而非正文）
    skip_pure_en_books: bool = False      # 是否跳过整本纯英文教材
    math_policy: str = "skip"             # "skip": 跳过仍残留复杂 LaTeX 的块/行; "keep": 保留原 LaTeX 交给下游转写
    skip_tables: bool = False             # 跳过 Markdown 表格（默认按“单元格，单元格”还原为标签行）
    skip_blank_fill_lines: bool = False   # 场景 2 默认保留习题，把 ____ 转为停顿占位
