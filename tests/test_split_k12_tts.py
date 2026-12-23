#!/usr/bin/env python3
"""
split_k12_tts.py 的测试集（仅依赖标准库）。

运行方式：
    source .venv/bin/activate
    python -m unittest tests.test_split_k12_tts -v

包含两部分：
1. TestUnits            —— 归一化、硬断行判定、LaTeX 块分类、切点保护、DP 打包等单元行为
2. TestFullDataset      —— 在真实 textbook.jsonl 上的集成测试：输出结构、缺陷约束、长度分布、文本保留
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from k12_tts import config, duration, normalize, parser, patterns, pipeline, segment

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "raw/textbook.jsonl"
BODY_TYPES = ("body", "list_item", "dialogue", "poetry")


def squash(text: str) -> str:
    """去掉所有空白，便于做与空格无关的包含判断。"""
    return re.sub(r"\s+", "", text)


class TestUnits(unittest.TestCase):
    def setUp(self):
        self.cfg = config.SplitConfig()

    def test_default_target_duration(self):
        text = "，".join(["春风吹过青青的草地", "小河静静流过山谷", "柳树长出新芽", "燕子飞回了故乡", "孩子们走出家门", "一起去河边放风筝"]) + "。"
        units = duration.estimate_read_units(text, self.cfg)
        self.assertEqual(duration.count_hanzi(text), 45)
        self.assertAlmostEqual(units, self.cfg.target_units)
        self.assertAlmostEqual(units / self.cfg.units_per_sec, 13)

    # ---- 归一化 ----
    def test_halfwidth_punctuation_becomes_fullwidth(self):
        cases = {
            "钱塘江大潮, 自古以来被称为天下奇观.": "钱塘江大潮，自古以来被称为天下奇观。",
            "有人告诉我们, 潮来了! 我们踮着脚往东望去": "有人告诉我们，潮来了！我们踮着脚往东望去",
            "好不好? \"": "好不好？”",
        }
        for src, want in cases.items():
            got, _ = normalize.normalize_chinese_punctuation(src, self.cfg)
            self.assertEqual(got, want, src)

    def test_numbers_are_protected(self):
        for src in ["我国陆地领土面积约 960 万平方千米", "现在是 8:05, 过 15 分钟就是 8:20", "全长 2.2 万多千米", "共 1,000 人,分 3 批"]:
            got, _ = normalize.normalize_chinese_punctuation(src, self.cfg)
            for token in ("960", "8:05", "8:20", "2.2", "1,000"):
                if token in src:
                    self.assertIn(token, got, src)
        self.assertEqual(normalize.normalize_chinese_punctuation("现在是 8:05, 过 15 分钟就是 8:20", self.cfg)[0], "现在是 8:05，过 15 分钟就是 8:20")

    def test_quotes_carry_across_wrapped_lines(self):
        state = False
        line1, state = normalize.normalize_chinese_punctuation("官员们一边看一边议论:“这么大", self.cfg, carry_open=state)
        line2, state = normalize.normalize_chinese_punctuation('的象，到底有多重呢?"', self.cfg, carry_open=state)
        self.assertEqual(line1, "官员们一边看一边议论：“这么大")
        self.assertEqual(line2, "的象，到底有多重呢？”")
        self.assertFalse(state)

    def test_swapped_and_misread_quotes(self):
        self.assertEqual(normalize.fix_swapped_quotes("”文景之治“"), "“文景之治”")
        # 正常相邻的两个引语不能被误改
        self.assertEqual(normalize.fix_swapped_quotes("以“万”或 “亿” 作单位"), "以“万”或 “亿” 作单位")
        got, _ = normalize.normalize_chinese_punctuation("的象，到底有多重呢？“", self.cfg, carry_open=True)
        self.assertEqual(got, "的象，到底有多重呢？”")

    def test_ellipsis_variants_and_orphan_leading_punctuation(self):
        for src, want in [
            ("恐龙时代….会发生些什么?", "恐龙时代……会发生些什么？"),
            ("咱们快把它捞上来! ”,", "咱们快把它捞上来！”，"),
            (". 用手绘或电脑制作宣传保护文物的小报。", "用手绘或电脑制作宣传保护文物的小报。"),
            ("岂不要叫那些富翁们齿冷三天?!", "岂不要叫那些富翁们齿冷三天？！"),
            ("3  读出下面各数。", "3 读出下面各数。"),
        ]:
            self.assertEqual(normalize.normalize_chinese_punctuation(src, self.cfg)[0], want, src)

    # ---- 硬断行判定 ----
    def test_is_certain_wrap(self):
        zh = [
            ("河山只在我梦萦，祖国已多年末亲近，可是", True),
            ("洋装虽然穿在身，我心依然是中国心，我的", True),
            ("中国的南海边画了一个圈。神话般地", True),
            ("今天天气很好", True),          # 下一行以“但是”开头
            ("野牛、朸和犀牛（洞窋壁画）", False),
            ("野牛（洞窋辟画）约公元前 12000 年西班牙阿尔塔米拉洞窟", False),
            ("一一故事片 《上甘岭》插曲领唱与合唱", False),
            ("稍慢优美、亲切地", False),      # 速度记号，以“地”结尾的短行
        ]
        nxt_wrap = "不管怎样也改变不了，我的中国心。"
        nxt_cont = "但是我们没有出去。"
        nxt_label = "约公元 30000 年法国肖韦洞窟"
        for cur, want in zh:
            nxt = nxt_cont if cur == "今天天气很好" else (nxt_label if not want else nxt_wrap)
            self.assertEqual(normalize.is_certain_wrap(cur, nxt, True), want, cur)
        self.assertTrue(normalize.is_certain_wrap("Joe often answers questions in English class. He is", "good at science.", False))
        self.assertFalse(normalize.is_certain_wrap("He is my father.", "She is my mother.", False))

    # ---- LaTeX 块分类 ----
    def test_classify_latex_block(self):
        self.assertEqual(normalize.classify_latex_block([r"\text{ 白鹭 }"]), ("heading", "白鹭"))
        self.assertEqual(normalize.classify_latex_block([r"\text { 示儿${ }^{1}$ }"]), ("heading", "示儿"))
        self.assertEqual(
            normalize.classify_latex_block([r"\begin{gathered}", r"\text { 浪淘沙（其七） } \\", r"\text { [唐]刘禹锡 }", r"\end{gathered}"]),
            ("heading", "浪淘沙（其七） [唐]刘禹锡"),
        )
        self.assertEqual(normalize.classify_latex_block([r"1 \text { 分 }=(\quad) \text { 秒 }"]), ("math", None))
        self.assertEqual(
            normalize.classify_latex_block([r"\begin{aligned}", r"& \text { xiǎo tù qīng qīng tiào } \\", r"& \text { 小兔轻轻跳, } \\", r"& \text { wǒ bù hǎo } \\", r"& \text { 我就不跟你们好。 }", r"\end{aligned}"]),
            ("lines", ["小兔轻轻跳,", "我就不跟你们好。"]),
        )
        # 错位的 $$：缓冲区里是正文，必须还原而不是当成公式丢弃
        kind, payload = normalize.classify_latex_block(["注意,操作过程中共选取了 6 次数,其中第 3 次选取的编号已舍弃；"])
        self.assertEqual(kind, "resync")

    def test_pinyin_annotation_detection(self):
        cases = {
            "shù xué tí sān sì dào": ("数学题, 三四道,", True),
            "shu xue ti san si dao": ("数学题, 三四道,", True),
            "He is my father.": ("他是我爸爸。", False),
            "good at": ("擅长", False),
            "This is my mum and dad": ("这是我爸爸妈妈。", False),
        }
        for line, (nxt, want) in cases.items():
            self.assertEqual(normalize.is_pinyin_annotation(line, nxt), want, line)

    # ---- 行内公式 ----
    def test_simplify_inline_latex(self):
        keep = [
            (r"（2）小于、等于 $90^{\circ}$ 的角叫锐角。", "（2）小于、等于 90° 的角叫锐角。"),
            (r"电视塔高 $h$ (单位: $\mathrm{km}$)", "电视塔高 h (单位: km)"),
            (r"比例 $2: 5$, 两种工艺", "比例 2: 5, 两种工艺"),
            ("$(2,4)$ 和 $（4$,2$）在同一位置吗?", "(2,4) 和 （4,2）在同一位置吗?"),
        ]
        for src, want in keep:
            got, complex_ = normalize.simplify_inline_latex(src)
            self.assertFalse(complex_, src)
            self.assertEqual(got, want, src)
        for src in [r"$r=\sqrt{2 R h}$", r"体积为 $\frac{1}{3} sh$ 的圆锥", r"此时可表示 $\mathrm{A}_{3}^{3}$ 种信号"]:
            _, complex_ = normalize.simplify_inline_latex(src)
            self.assertTrue(complex_, src)
        got, complex_ = normalize.simplify_inline_latex(r"$\begin{array}{l} \\ \text { 能够丰富地想象。 } \\ \text { 贴近我们的生活。 } \\ \end{array}$")
        self.assertFalse(complex_)
        self.assertEqual(got, "能够丰富地想象。贴近我们的生活。")

    # ---- 切点保护 ----
    def atoms(self, text, levels=("L1", "L2", "L3"), zh=True):
        return [(a.text, a.end_level) for a in segment._split_by_levels(text, set(levels), zh, self.cfg)]

    def test_split_points_attach_closing_quotes_and_punctuation(self):
        self.assertEqual(self.atoms("意思是“你善于跟老人打交道吗？”。这里be good with sth."), [("意思是“你善于跟老人打交道吗？”。", "L1"), ("这里be good with sth.", "L4")])
        self.assertEqual(self.atoms("齿冷三天？！清贫，洁白朴素的生活，正是我们革命者能够战胜许多困难的地方！")[0], ("齿冷三天？！", "L1"))

    def test_split_points_never_start_with_closing_punctuation(self):
        text = "大家跟着叫起来：“糟啦，糟啦！咱们快把它捞上来！”，猴子们爬上了井旁边的大树。老猴子倒挂在树上。"
        for atom, _ in self.atoms(text):
            self.assertFalse(atom[0] in "，。！？；：、”’）)", atom)

    def test_split_points_protect_paired_spans_and_numbers(self):
        # 成对短引语内部（含其中的逗号）不切，引语外的逗号才是切点
        got = self.atoms("法国著名雕塑家罗丹曾说：“美，是到处都有的。”让我们用照相机，寻找美的踪迹。", ("L3",))
        self.assertEqual([a for a, _ in got], ["法国著名雕塑家罗丹曾说：“美，是到处都有的。”让我们用照相机，", "寻找美的踪迹。"])
        got = self.atoms("我国疆域辽阔（南北气候差异显著，东西时间差异大），面积约 960 万平方千米，居世界第三位。", ("L3",))
        self.assertEqual([a for a, _ in got], ["我国疆域辽阔（南北气候差异显著，东西时间差异大），", "面积约 960 万平方千米，", "居世界第三位。"])
        # 千分位不是切点，数列逗号是切点
        got = self.atoms("共 1,000 人；数据 16,16.1,16.2，结果如下")
        self.assertTrue(any("1,000" in a for a, _ in got))
        self.assertEqual([a for a, _ in got if a.startswith("16.")], ["16.1,", "16.2，"])
        # 题号 “1.” 不是切点，缩写 Mr. 不是切点
        self.assertEqual([a for a, _ in self.atoms("1.Who is clever? 2. Where is it? It costs 3.5 yuan. Mr. Li said OK.", zh=False)], ["1.Who is clever?", "2. Where is it?", "It costs 3.5 yuan.", "Mr. Li said OK."])

    def test_split_points_english_inside_chinese_block(self):
        got = self.atoms("4 After Li Daiyu arrived in Toronto,the largest city in Canada,they had a few hours. 李黛予来到多伦多后，只有几个小时。")
        self.assertEqual([lvl for _, lvl in got], ["L3", "L3", "L1", "L3", "L1"])

    # ---- DP 打包 ----
    def pack(self, text, zh=True):
        atoms = segment.decompose_to_atoms(text, zh, self.cfg)
        return segment.pack_atoms_dp(atoms, zh, self.cfg)

    def test_dp_keeps_segments_within_hard_bounds_and_balanced(self):
        text = "奥运会主题曲是每届奥运会的主办国或主办地自行创作（征集）的、能反映当地人文特色和奥林匹克精神的歌曲，目前影响比较大的有汉城奥运会的《手拉手》、巴塞罗那奥运会的《巴塞罗那》、亚特兰大奥运会的《召唤英雄》等。"
        segs = self.pack(text)
        self.assertGreaterEqual(len(segs), 2)
        units = [duration.estimate_read_units(s, self.cfg) for s, _, _ in segs]
        self.assertTrue(all(u <= self.cfg.hard_max_units for u in units), units)
        self.assertLess(max(units) - min(units), 12, units)   # 均衡拆分，而不是 46 + 18
        self.assertEqual("".join(s for s, _, _ in segs), text)

    def test_dp_merges_short_sentences_without_cutting_mid_clause(self):
        text = "钱塘江大潮，自古以来被称为天下奇观。农历八月十八是一年中传统的观潮日。这一天早上，我们来到了海宁市的盐官镇，据说这里是观潮最好的地方。"
        segs = self.pack(text)
        self.assertEqual("".join(s for s, _, _ in segs), text)
        for seg, lvl, _ in segs[:-1]:
            self.assertEqual(lvl, "L1", seg)              # 只在完整句末切
            self.assertNotRegex(seg, r"[，、；：]$")        # 不以逗号/顿号结尾
        # 任何片段都不能是“上一整句 + 下一句的半截”
        for seg, _, _ in segs[:-1]:
            self.assertTrue(seg.endswith(("。", "！", "？")), seg)

    def test_dp_does_not_swallow_opening_quote_of_next_paragraph(self):
        atoms = segment.decompose_to_atoms("父亲说：“你们爱吃花生吗？”", True, self.cfg) + segment.decompose_to_atoms("父亲说：“花生的好处很多，有一样最可贵。它的果实埋在地里，不像桃子、石榴、苹果那样，把鲜红嫩绿的果实高高地挂在枝上，使人一见就生爱慕之心。”", True, self.cfg)
        segs = segment.pack_atoms_dp(atoms, True, self.cfg)
        for seg, _, _ in segs[:-1]:
            self.assertFalse(seg.endswith("“"), seg)
            self.assertFalse(seg.endswith("："), seg)

    def test_fallback_split_space_free_long_string(self):
        text = "650+340，370+480，390+250，520+300840-560，750-540，440-150，600-240，870-650，330+280，910-620，180+260，450-190，"
        segs = self.pack(text, zh=False)
        self.assertGreater(len(segs), 1)
        self.assertTrue(all(duration.estimate_read_units(s, self.cfg) <= self.cfg.hard_max_units for s, _, _ in segs))

    # ---- 题号行合并 ----
    def test_marker_only_line_merges_with_next_line(self):
        blocks = parser.parse_book_to_blocks("(11)\n（1）你能用一张长方形纸折出下面度数的角吗?\n（2）将一张圆形纸对折三次后展开?", self.cfg, Counter())
        texts = [b.text for b in blocks if b.seg_type != "boundary"]
        self.assertEqual(texts[0], "(11)（1）你能用一张长方形纸折出下面度数的角吗？")


@unittest.skipUnless(DATA.exists(), f"未找到数据集 {DATA}")
class TestFullDataset(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = config.SplitConfig()
        cls.books = []
        cls.chunks_by_book = {}
        cls.stats = Counter()
        with DATA.open(encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                cls.books.append(rec)
                cls.chunks_by_book[rec["id"]] = pipeline.split_book_for_tts(rec, cls.cfg, cls.stats)
        cls.chunks = [c for chs in cls.chunks_by_book.values() for c in chs]
        cls.body_zh = [c for c in cls.chunks if c["is_zh"] and c["seg_type"] in BODY_TYPES]

    def book_with(self, needle: str):
        for rec in self.books:
            if needle in rec["content"]:
                return rec["id"]
        self.fail(f"数据集中未找到: {needle!r}")

    def chunks_containing(self, book_id: str, fragment: str):
        frag = squash(fragment)
        return [c for c in self.chunks_by_book[book_id] if frag in squash(c["text"])]

    # ---- 结构 ----
    def test_output_schema_and_indices(self):
        required = {"book_id", "subset", "chunk_idx", "seg_type", "is_zh", "text", "hanzi_count", "read_units", "est_duration_s", "end_level", "boundary", "pause_after_ms"}
        self.assertGreater(len(self.chunks), 200_000)
        for c in self.chunks[:5000] + self.chunks[-5000:]:
            self.assertEqual(set(c), required)
        for bid, chs in self.chunks_by_book.items():
            self.assertEqual([c["chunk_idx"] for c in chs], list(range(len(chs))), bid)
            self.assertTrue(all(c["book_id"] == bid for c in chs))

    def test_chunk_text_is_consistent_with_counts(self):
        for c in self.chunks[::7]:
            self.assertEqual(c["hanzi_count"], len(re.findall(r"[一-鿿]", c["text"])))
            self.assertAlmostEqual(c["read_units"], round(duration.estimate_read_units(c["text"], self.cfg), 1), places=0)
            self.assertTrue(c["text"] == c["text"].strip())
            self.assertTrue(0 < c["pause_after_ms"] <= 1000)

    # ---- 缺陷约束（当前实现下均为 0） ----
    def test_no_defective_chunks(self):
        html = re.compile(r"</?(?:br|p|div|span|table|tr|td|th|b|i|u|a|sup|sub|font|em|strong|h\d)\b[^>]*>")
        latex = re.compile(r"\\[a-zA-Z]{2,}")
        leading = "，。！？；：、”’」』）)】］]〕》〉,.?!;:"
        for c in self.chunks:
            t = c["text"]
            self.assertTrue(t and re.search(r"\w", t), c)
            self.assertNotRegex(t, html, c)
            self.assertNotRegex(t, latex, c)
            self.assertNotIn("$", t, c)
            self.assertLessEqual(c["read_units"], self.cfg.hard_max_units + 0.05, c)
            self.assertFalse(t.endswith(("“", "‘", "（", "(", "《", "【", "[")), c)
            if c["seg_type"] not in ("heading_l1", "heading") and t[0] in leading:
                # 仅允许极少数 OCR 垃圾行（如 “: (your mother/usually/get up)” “.C. Janssen…”）以 . 或 : 开头
                self.assertIn(t[0], ".:", c)
        stray = [c for c in self.chunks if c["text"][0] in ".:"]
        self.assertLessEqual(len(stray), 10)
        for c in stray:
            self.assertGreaterEqual(c["read_units"], 3, c)   # 其余纯标点片段都已被剔除

    def test_no_swallowed_prose_or_pinyin_leak(self):
        # 曾经的缺陷形态：$$ 错位后正文被吞成“标题”、拼音行被当正文输出
        for c in self.chunks:
            t = c["text"]
            self.assertFalse(c["seg_type"] in ("heading_l1", "heading") and c["read_units"] > self.cfg.soft_max_units, c)
            # 带声调字母的整行拼音（注音）不得作为正文输出；不带声调的需结合下一行判断，交由模块自身处理
            self.assertFalse(patterns.has_pinyin_tone_mark(t) and normalize.is_pinyin_annotation(t, ""), c)

    # ---- 长度分布 ----
    def percent(self, arr, p):
        arr = sorted(arr)
        return arr[min(int(p * len(arr)), len(arr) - 1)]

    def test_length_distribution_of_chinese_body(self):
        hz = [c["hanzi_count"] for c in self.body_zh]
        self.assertGreater(len(hz), 130_000)
        self.assertTrue(36 <= self.percent(hz, 0.5) <= 40, self.percent(hz, 0.5))
        self.assertLessEqual(self.percent(hz, 0.90), 55)
        self.assertLessEqual(self.percent(hz, 0.99), 62)
        self.assertGreaterEqual(sum(1 for x in hz if 35 <= x <= 55) / len(hz), 0.52)
        units = [c["read_units"] for c in self.body_zh]
        self.assertGreaterEqual(sum(1 for x in units if self.cfg.hard_min_units <= x <= self.cfg.hard_max_units) / len(units), 0.76)
        secs = [c["est_duration_s"] for c in self.body_zh]
        self.assertTrue(10.2 <= sum(secs) / len(secs) <= 11.2, sum(secs) / len(secs))

    def test_cut_points_end_on_sentence_boundaries(self):
        ends = Counter(c["end_level"] for c in self.body_zh)
        n = len(self.body_zh)
        self.assertGreaterEqual(ends["L1"] / n, 0.75)
        self.assertLessEqual(ends["L4"] / n, 0.07)

    # ---- 文本保留与回归用例 ----
    def assert_preserved(self, needle_in_source: str, expected_in_output: str):
        bid = self.book_with(needle_in_source)
        self.assertTrue(self.chunks_containing(bid, expected_in_output), f"输出中未保留: {expected_in_output!r}")

    def test_known_passages_are_preserved(self):
        # 普通散文
        self.assert_preserved("钱塘江大潮，自古以来被称为天下奇观。", "钱塘江大潮，自古以来被称为天下奇观。")
        # 对话
        self.assert_preserved("父亲说: “你们爱吃花生吗?”", "父亲说：“你们爱吃花生吗？”")
        # OCR 硬断行的歌词被接回
        self.assert_preserved("河山只在我梦萦", "河山只在我梦萦，祖国已多年末亲近，可是不管怎样也改变不了，我的中国心。")
        self.assert_preserved("洋装虽然穿在身", "洋装虽然穿在身，我心依然是中国心，我的江、长城，黄山、黄河在我心中重千斤")
        # 拼音对照的 $$ 块只保留汉字行
        self.assert_preserved("xiǎo tù xiǎo tù qīng qīng tiào", "小兔小兔轻轻跳，")
        bid = self.book_with("xiǎo tù xiǎo tù qīng qīng tiào")
        self.assertFalse([c for c in self.chunks_by_book[bid] if "xiǎo" in c["text"]])
        # 带脚注的诗题
        self.assert_preserved("示儿${ }^{1}$", "示儿")
        self.assertFalse([c for c in self.chunks_by_book[self.book_with("示儿${ }^{1}$")] if "$" in c["text"] or "^" in c["text"]])
        # $$ 错位后被吞的正文与标题
        self.assert_preserved("注意，操作过程中共选取了 10 次数.", "注意，操作过程中共选取了 10 次数。")
        self.assert_preserved("注意，操作过程中共选取了 10 次数.", "3. 分层抽样")
        # 跨行行内公式前后的正文
        self.assert_preserved("1.我们手拉手，友谊传四方。$", "1.我们手拉手，友谊传四方。")
        self.assert_preserved("1.我们手拉手，友谊传四方。$", "生活一天天更美好更欢畅。")
        # 简单行内公式转写为可读文本
        self.assert_preserved("小于、等于 $90^{\\circ}$ 的角叫锐角", "小于、等于 90° 的角叫锐角")
        # 行尾标点被挤到下一行行首
        self.assert_preserved("。所以, 它在地面上出现的时候", "所以，它在地面上出现的时候，身上常有许多潮湿的泥点。")
        # 纯题号行与下一行合并
        self.assert_preserved("(11)\n（1）你能用一张长方形纸", "(11)（1）你能用一张长方形纸折出下面度数的角吗")
        # 表格行还原为文本
        self.assert_preserved("| sports centre | King Street |", "sports centre，King Street")

    def test_captions_do_not_glue_to_paragraphs(self):
        bid = self.book_with("野牛、朸和犀牛")
        for c in self.chunks_by_book[bid]:
            both = "阿尔塔米拉洞窟" in c["text"] and "西班牙北部的阿尔塔米拉洞窟壁画最初被发现时" in c["text"]
            self.assertFalse(both and "约公元前" in c["text"], c["text"])
        self.assertTrue(self.chunks_containing(bid, "西班牙北部的阿尔塔米拉洞窟壁画最初被发现时"))

    def test_bilingual_line_is_split_by_english_punctuation(self):
        bid = self.book_with("the largest and wealthiest city in Canada")
        hits = [c for c in self.chunks_by_book[bid] if "After Li Daiyu and her cousin arrived in Toronto" in c["text"]]
        self.assertTrue(hits)
        self.assertTrue(all(c["read_units"] <= self.cfg.hard_max_units for c in hits))

    def test_hanzi_retention(self):
        src = sum(len(re.findall(r"[一-鿿]", rec["content"])) for rec in self.books)
        out = sum(c["hanzi_count"] for c in self.chunks)
        self.assertGreaterEqual(out / src, 0.93)
        by_stage = {}
        for rec in self.books:
            by_stage.setdefault(rec["subset"], [0, 0])[0] += len(re.findall(r"[一-鿿]", rec["content"]))
            by_stage[rec["subset"]][1] += sum(c["hanzi_count"] for c in self.chunks_by_book[rec["id"]])
        self.assertGreaterEqual(by_stage["xiaoxue"][1] / by_stage["xiaoxue"][0], 0.98)

    def test_determinism(self):
        for rec in self.books[::40]:
            again = pipeline.split_book_for_tts(rec, self.cfg, Counter())
            self.assertEqual([c["text"] for c in again], [c["text"] for c in self.chunks_by_book[rec["id"]]])

    def test_math_policy_keep_retains_formulas(self):
        rec = next(r for r in self.books if "电视塔高 $h$" in r["content"] or "r=\\sqrt{2 R h}" in r["content"])
        kept = pipeline.split_book_for_tts(rec, config.SplitConfig(math_policy="keep"), Counter())
        self.assertTrue(any("$" in c["text"] or "\\" in c["text"] for c in kept))

    def test_cli_writes_valid_jsonl(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "chunks.jsonl"
            proc = subprocess.run(
                [sys.executable, str(ROOT / "split_k12_tts.py"), "-i", str(DATA), "-o", str(out), "--limit-books", "3", "--sample", "0"],
                capture_output=True, text=True, cwd=str(ROOT), check=True,
            )
            self.assertIn("汉字保留率", proc.stdout)
            rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(rows), sum(len(self.chunks_by_book[r["id"]]) for r in self.books[:3]))
            self.assertEqual({r["book_id"] for r in rows}, {r["id"] for r in self.books[:3]})


if __name__ == "__main__":
    unittest.main(verbosity=2)
