#!/usr/bin/env python3
"""
clean_k12_tts.py 的测试集（仅依赖标准库）。

运行方式：
    source .venv/bin/activate
    python -m unittest -v          # 同时运行 test_split_k12_tts.py 与本文件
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

from k12_tts import clean as c

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "out/k12_tts_chunks.jsonl"
KEPT = ROOT / "out/k12_tts_chunks_clean.jsonl"
REJ = ROOT / "out/k12_tts_chunks_rejected.jsonl"
CJK = re.compile(r"[一-鿿]")


def chunk(text: str, **fields) -> dict:
    rec = {"book_id": "b", "subset": "xiaoxue", "chunk_idx": 0, "seg_type": "body", "is_zh": True,
           "text": text, "hanzi_count": len(CJK.findall(text)), "read_units": 0, "est_duration_s": 0,
           "end_level": "L1", "boundary": "none", "pause_after_ms": 450}
    rec.update(fields)
    return rec


class TestHardRejectRules(unittest.TestCase):
    def test_r1a_digits_and_symbols_only(self):
        for t in ["1", "(2) 106 × 30=", "650+340，370+480，", "8+7=，9+6=", "17 %，45 %，99 %", "√ ×"]:
            self.assertEqual(c.reject_reasons(chunk(t, is_zh=False)), ["R1a"], t)
        # 含字母或汉字的不算
        self.assertEqual(c.reject_reasons(chunk("Who’s he? He is my father.", is_zh=False)), [])
        self.assertEqual(c.reject_reasons(chunk("小明的身高是 150 厘米。")), [])

    def test_r1b_no_readable_word_in_chinese_chunk(self):
        self.assertEqual(c.reject_reasons(chunk("Hm", hanzi_count=0)), ["R1b"])
        self.assertEqual(c.reject_reasons(chunk("x y", hanzi_count=0)), ["R1b"])
        # 英文片段不适用 R1b；有 3 字母以上英文词的不适用
        self.assertEqual(c.reject_reasons(chunk("Hm", hanzi_count=0, is_zh=False)), [])
        self.assertEqual(c.reject_reasons(chunk("Unit 1 My Family", hanzi_count=0)), [])

    def test_r2_garbage_characters(self):
        for t in ["大地都被震得䇉动起来。", "作为你㭉耀的见证。", "含扩展 B 区字𠀾的句子。", "私用区字符也要剔除。"]:
            self.assertEqual(c.reject_reasons(chunk(t)), ["R2"], t)
        for t in ["理解这首歌曲的内涵，用深情的声音演唱。", "龙是中国文化的象征。", "鲁迅（1881—1936），浙江绍兴人。"]:
            self.assertEqual(c.reject_reasons(chunk(t)), [], t)

    def test_r4a_exercise_operations(self):
        for t in ["我可以运用( )( )方法，表现自己的感受。", "在()里填上适当的数。", "完成下面的表格____。",
                  "画线将每种生物与它所在的生态系统连接起来。", "连一连。", "照样子写句子。", "把正确的读音圈出来。"]:
            self.assertIn("R4a", c.reject_reasons(chunk(t)), t)
        self.assertEqual(c.reject_reasons(chunk("使用刀具时，请注意安全！")), [])

    def test_r4b_figure_references(self):
        for t in ["结合上图，说明食物是怎样生产出来的。", "如图 4-16所示，闭环控制系统还包括反馈与比较的环节。",
                  "看图写话。", "右图是一幅马赛克镶嵌画。", "酒精灯的使用方法见图 1-28。"]:
            self.assertIn("R4b", c.reject_reasons(chunk(t)), t)
        self.assertEqual(c.reject_reasons(chunk("图画或照片就更好了。")), [])

    def test_multiple_reasons_are_all_reported(self):
        self.assertEqual(c.reject_reasons(chunk("( ) 䇉 如图所示。")), ["R2", "R4a", "R4b"])

    def test_keep_figure_refs_toggle(self):
        rules = c.active_rules(keep_figure_refs=True)
        self.assertEqual([r.code for r in rules], ["R1a", "R1b", "R2", "R4a"])
        self.assertEqual(c.reject_reasons(chunk("如图所示，接入电源。"), rules), [])
        self.assertEqual(c.reject_reasons(chunk("( ) 如图所示。"), rules), ["R4a"])
        self.assertEqual(c.active_rules(), c.HARD_REJECT_RULES)


class TestCli(unittest.TestCase):
    def run_cli(self, source: list[dict], *extra: str):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "in.jsonl"
            out, rej, txt = Path(tmp) / "out.jsonl", Path(tmp) / "rej.jsonl", Path(tmp) / "text.txt"
            src.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in source), encoding="utf-8")
            proc = subprocess.run(
                [sys.executable, str(ROOT / "clean_k12_tts.py"), "-i", str(src), "-o", str(out),
                 "--rejected", str(rej), "--source", str(Path(tmp) / "missing.jsonl"), "--text-out", str(txt), *extra],
                capture_output=True, text=True, cwd=str(ROOT), check=True,
            )
            return proc.stdout, list(c.iter_chunks(out)), list(c.iter_chunks(rej)), txt.read_text(encoding="utf-8").split("\n")[:-1] if txt.exists() else None

    def test_disable_text_export(self):
        _, kept, rejected, lines = self.run_cli([chunk("你好。")], "--text-out", "")
        self.assertIsNone(lines)
        self.assertEqual((len(kept), len(rejected)), (1, 0))

    def test_no_hanzi(self):
        for rows in ([], [chunk("Hello", is_zh=False)]):
            with self.subTest(rows=rows):
                _, kept, rejected, _ = self.run_cli(rows)
                self.assertEqual(kept, rows)
                self.assertEqual(rejected, [])

    def test_cli_partitions_input_and_keeps_text_intact(self):
        rows = [
            chunk("钱塘江大潮，自古以来被称为天下奇观。", chunk_idx=0),
            chunk("(2) 106 × 30=", chunk_idx=1, is_zh=False),
            chunk("如图 4-16所示，闭环控制系统还包括反馈与比较的环节。", chunk_idx=2),
            chunk("理解这首歌曲的内涵，用深情的声音演唱。", chunk_idx=3, seg_type="short_label"),
        ]
        stdout, kept, rejected, text_lines = self.run_cli(rows)
        self.assertEqual([r["chunk_idx"] for r in kept], [0, 3])
        self.assertEqual([r["chunk_idx"] for r in rejected], [1, 2])
        self.assertEqual([r["reject_reason"] for r in rejected], [["R1a"], ["R4b"]])
        self.assertEqual(kept[0]["text"], rows[0]["text"])
        self.assertNotIn("reject_reason", kept[0])
        self.assertIn("输入 4 条 → 剔除 2 条（50.00%），保留 2 条", stdout)
        self.assertEqual(text_lines, [f"000001\t{rows[0]['text']}", f"000002\t{rows[3]['text']}"])   # 纯文本：序号<TAB>文本

    def test_cli_text_without_ids(self):
        rows = [chunk("钱塘江大潮，自古以来被称为天下奇观。", chunk_idx=0), chunk("(2) 106 × 30=", chunk_idx=1, is_zh=False)]
        stdout, kept, rejected, text_lines = self.run_cli(rows, "--text-no-id")
        self.assertIn("每行只有文本", stdout)
        self.assertEqual(text_lines, [rows[0]["text"]])

    def test_cli_keep_figure_refs(self):
        rows = [chunk("如图 4-16所示，闭环控制系统还包括反馈与比较的环节。", chunk_idx=0),
                chunk("( ) 如图所示。", chunk_idx=1)]
        stdout, kept, rejected, text_lines = self.run_cli(rows, "--keep-figure-refs")
        self.assertIn("已关闭 R4b", stdout)
        self.assertEqual([r["chunk_idx"] for r in kept], [0])
        self.assertEqual([r["reject_reason"] for r in rejected], [["R4a"]])


@unittest.skipUnless(SRC.exists() and KEPT.exists() and REJ.exists(), "缺少切分/清洗产物，先运行两个脚本")
class TestCleanedOutput(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.src = list(c.iter_chunks(SRC))
        cls.kept = list(c.iter_chunks(KEPT))
        cls.rej = list(c.iter_chunks(REJ))

    def key(self, r):
        return (r["book_id"], r["chunk_idx"])

    def test_kept_and_rejected_partition_the_input(self):
        self.assertEqual(len(self.kept) + len(self.rej), len(self.src))
        keys = Counter(self.key(r) for r in self.kept + self.rej)
        self.assertEqual(len(keys), len(self.src))
        self.assertTrue(all(v == 1 for v in keys.values()))
        src_text = {self.key(r): r["text"] for r in self.src}
        for r in self.kept + self.rej:
            self.assertEqual(r["text"], src_text[self.key(r)])   # 本阶段只剔除，不修改任何文本

    def test_rules_agree_with_output(self):
        for r in self.kept:
            self.assertEqual(c.reject_reasons(r), [], r["text"])
        for r in self.rej:
            self.assertTrue(r["reject_reason"])
            self.assertEqual(c.reject_reasons(r), r["reject_reason"])

    def test_only_hard_rejects_are_removed(self):
        """软标记类别必须仍然保留：逗号截断、无标点结尾、过短、标题/标签、含 OCR 错字的片段。"""
        ends = Counter(r["end_level"] for r in self.kept)
        self.assertGreater(ends["L3"], 15_000)
        self.assertGreater(ends["L4"], 5_000)
        types = Counter(r["seg_type"] for r in self.kept)
        for t in ("heading", "heading_l1", "label", "short_label", "list_item", "dialogue", "poetry"):
            self.assertGreater(types[t], 500, t)
        self.assertTrue(any(r["seg_type"] == "body" and r["hanzi_count"] < 10 for r in self.kept))
        # 已确认的 OCR 错字原样保留（修复不属于本阶段）
        self.assertTrue(any("干万匹" in r["text"] or "大平洋" in r["text"] or "末来" in r["text"] for r in self.kept))
        self.assertFalse(any("→" in r["text"] and "未来" in r["text"] and "末来" in r["text"] for r in self.kept))

    def test_plain_text_export(self):
        txt = ROOT / "out/k12_tts_text.txt"
        if not txt.exists():
            self.skipTest("未导出纯文本")
        lines = txt.read_text(encoding="utf-8").split("\n")
        self.assertEqual(lines[-1], "")
        lines = lines[:-1]
        self.assertEqual(len(lines), len(self.kept))
        # 序号从 000001 起连续，文本部分与清洗结果逐行一致
        self.assertEqual([ln.split("\t", 1)[0] for ln in lines[::997] + lines[-1:]],
                         [f"{i + 1:06d}" for i in list(range(0, len(lines), 997)) + [len(lines) - 1]])
        self.assertEqual([ln.split("\t", 1)[1] for ln in lines], [r["text"] for r in self.kept])
        self.assertTrue(all(len(ln.split("\t")) == 2 and ln.split("\t")[1].strip() for ln in lines))

    def test_expected_scale(self):
        n_rej = len(self.rej)
        self.assertTrue(9_000 <= n_rej <= 10_500, n_rej)
        self.assertGreater(len(self.kept), 240_000)
        self.assertGreater(len(self.kept) / len(self.src), 0.95)
        kept_hanzi = sum(r["hanzi_count"] for r in self.kept)
        src_hanzi = sum(r["hanzi_count"] for r in self.src)
        self.assertGreater(kept_hanzi / src_hanzi, 0.96)

    def test_every_rejected_chunk_hits_a_rule(self):
        codes = Counter(code for r in self.rej for code in r["reject_reason"])
        self.assertEqual(set(codes), {"R1a", "R1b", "R2", "R4a", "R4b"})
        self.assertGreater(codes["R1a"], 2_000)
        self.assertGreater(codes["R2"], 1_500)
        self.assertGreater(codes["R4b"], 3_000)


if __name__ == "__main__":
    unittest.main(verbosity=2)
