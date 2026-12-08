"""Unit tests for vocabulary integrity and GlyphWiki KAGE parser."""

from __future__ import annotations

import unittest

import numpy as np

from data_pipeline.canonical_ascii import build_canonical_ascii_and_symbols
from data_pipeline.canonical_kana import build_canonical_kana
from data_pipeline.glyphwiki_parser import GlyphWikiDB, merge_kage_strokes, resample_polyline
from vocab import BLANK_ID, BLANK_TOKEN, load_vocab


class TestVocab(unittest.TestCase):
    def test_vocab_structure_and_uniqueness(self) -> None:
        vocab = load_vocab()
        self.assertEqual(vocab.tokens[BLANK_ID], BLANK_TOKEN)
        self.assertGreater(vocab.num_classes, 3300)
        # No duplicate tokens
        self.assertEqual(len(vocab.tokens), len(set(vocab.tokens)))
        # Key scripts covered
        for ch in ["あ", "ん", "ア", "ー", "0", "9", "A", "z", "。", "亜", "腕", "鬱", "誰", "麺", "鍵"]:
            self.assertIn(ch, vocab.char_to_id)

    def test_encode_decode_ctc(self) -> None:
        vocab = load_vocab()
        text = "明日の天気は晴れ!"
        ids = vocab.encode(text)
        self.assertEqual(vocab.decode_ids(ids), text)
        # Simulated CTC path with blanks and repeats
        ctc_ids = [0, ids[0], ids[0], 0, ids[1], 0, 0, ids[2], ids[2], ids[2]]
        self.assertEqual(vocab.decode_ids(ctc_ids, collapse_ctc=True), text[:3])


class TestKageParser(unittest.TestCase):
    def test_primitive_strokes_and_component_recursion(self) -> None:
        # Synthetic KAGE DB covering types 1, 2, 3, 4, 6, 7, 99
        entries = {
            "part_box": (
                "1:0:0:20:20:20:180$"
                "1:0:13:20:20:180:20$"
                "1:22:0:180:20:180:180$"
                "1:0:0:20:180:180:180"
            ),
            "u53e3-j": "99:0:0:40:40:160:160:part_box",
            "u4e59-j": "4:0:5:30:40:150:40:160:170",
            "u4eba-j": "7:0:7:100:20:100:80:80:140:30:180$2:0:8:95:75:130:130:175:180",
            "u306e-j": "6:0:7:100:40:160:80:160:150:80:170",
            "u533a-j": "3:0:0:40:40:40:170:170:170",
        }
        db = GlyphWikiDB(entries)

        # 口: 4 KAGE lines, but top+right (a3=13 -> a2=22 at (180,20)) should merge into 3 strokes!
        name, strokes = db.extract_char_strokes("口")
        self.assertEqual(name, "u53e3-j")
        self.assertEqual(len(strokes), 3)
        for st in strokes:
            self.assertGreaterEqual(st.min(), 0.19)
            self.assertLessEqual(st.max(), 0.81)

        # 乙 (type 4), 人 (types 7 & 2), の (type 6), 区 (type 3)
        for ch, expected_strokes in [("乙", 1), ("人", 2), ("の", 1), ("区", 1)]:
            _, st = db.extract_char_strokes(ch)
            self.assertEqual(len(st), expected_strokes, f"Failed for {ch}")
            self.assertTrue(np.all(np.isfinite(st[0])))

    def test_resample_uniform(self) -> None:
        pts = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.float32)
        res = resample_polyline(pts, step=0.25)
        self.assertEqual(len(res), 5)
        np.testing.assert_allclose(res[:, 0], [0.0, 0.25, 0.5, 0.75, 1.0], atol=1e-5)

    def test_canonical_kana_and_ascii_coverage(self) -> None:
        vocab = load_vocab()
        kana = build_canonical_kana()
        ascii_map = build_canonical_ascii_and_symbols()

        # Every hiragana & katakana in vocab is covered
        for cat in ("hiragana", "katakana"):
            for idx in vocab.categories[cat]:
                ch = vocab.tokens[idx]
                self.assertIn(ch, kana, f"Missing kana {ch}")
                self.assertGreater(len(kana[ch]), 0)

        # Spot-check textbook stroke counts
        expected_counts = {
            "あ": 3, "い": 2, "く": 1, "し": 1, "つ": 1, "の": 1, "へ": 1, "ん": 1,
            "が": 5, "ぱ": 4,
            "ア": 2, "イ": 2, "ニ": 2, "ノ": 1, "フ": 1, "ロ": 3, "ー": 1,
        }
        for ch, exp in expected_counts.items():
            self.assertEqual(len(kana[ch]), exp, f"Stroke count mismatch for {ch}")

        # Every ASCII digit, Latin letter, and ASCII symbol is covered
        for cat in ("digits", "latin_upper", "latin_lower", "ascii_symbols"):
            for idx in vocab.categories[cat]:
                ch = vocab.tokens[idx]
                self.assertIn(ch, ascii_map, f"Missing ASCII {ch}")
                self.assertGreater(len(ascii_map[ch]), 0)


if __name__ == "__main__":
    unittest.main()
