"""合成時間軸，驗證缺聲音、位置不明或缺早期用法時保留原稿。"""
from pathlib import Path
import tempfile
import unittest

from voco_pronunciation_spans import SpanIndex


def head(text, peaks, sounds, times):
    return {"chars": {"text": text, "peaks": peaks}, "phones": {"text": sounds, "peaks": times}}


def latin(form, phone=None):
    return head("看" + form + "版本", [2, 6, 8, 10, 12, 20, 24], phone or form, [6, 8, 10, 12])


class WordTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        table = Path(folder.name) / "index.tsv"
        with table.open("w") as f:
            print("vocotype.acoustic.1\ta\tb\tc", file=f)
            for key, n in {"M:Beta:版本": 5, "A:beta:beto": 2, "L:位司機": 5, "R:司機到": 2,
                           "T:二木": 4, "J:二木的版本": 1}.items():
                print("span", key, *(f"{i},g{i},p{i}" for i in range(1, n + 1)), sep="\t", file=f)
            for char, sound in zip("絲司期機目木", ["ㄙˉ", "ㄙˉ", "ㄑㄧˊ", "ㄐㄧˉ", "ㄇㄨˋ", "ㄇㄨˋ"]):
                print("phone", char, sound, sep="\t", file=f)
            print("term", "二木", "ㄦˋㄇㄨˋ", sep="\t", file=f)
        self.index = SpanIndex(table)

    def test_mixed(self):
        h = [latin("beta"), latin("beta"), latin("beto")]
        text = "請看貝塔版本。"
        match = self.index.match(text, h, 6, "z")[0]
        self.assertEqual((match["offset"], match["before"], match["after"]), (2, "貝塔", " Beta "))
        self.assertIsNone(self.index.match(text, h, 4, "z"))
        self.assertIsNone(self.index.match(text, h, 6, "p1"))
        self.assertIsNone(self.index.match(text, h[:2] + [latin("beto", "solo")], 6, "z"))
        for t in ["別看貝塔版本", text + "貝塔", "請看貝三版本", "請看貝他版本", "請看貝塔版本…", "請看貝塔改版"]:
            self.assertIsNone(self.index.match(t, h, 6, "z"))
        del self.index.contexts["A:beta:beto"]
        self.assertIsNone(self.index.match(text, h, 6, "z"))

    def test_multi_syllable(self):
        h = head("那位司機到了", [1, 4, 9, 16, 20, 23], "ㄙˉㄐㄧˉ", [8, 10, 14, 16, 18])
        text = "那位絲期到了"
        self.assertEqual(self.index.match(text, [h] * 3, 6, "z")[0]["after"], "司機")
        other = head(h["chars"]["text"], h["chars"]["peaks"], "ㄙˉㄐㄧˉ", [3, 5, 14, 16, 18])
        self.assertIsNone(self.index.match(text, [h, other, h], 6, "z"))
        del self.index.contexts["R:司機到"]
        self.assertIsNone(self.index.match(text, [h] * 3, 6, "z"))

    def test_phrase_protected_word_zero_opposition_and_phone_dropout(self):
        # 詞頻表內但個人歷史 0 次使用、且雙側佐證皆 >= 4 日時可放行；允許單路缺聲調或單音節只出聲母
        self.index.vocabulary.add("絲期")
        self.index.contexts["R:司機到"] = "\t".join(f"{i},g{i},p{i}" for i in range(1, 5))
        full = head("那位司機到了", [1, 4, 9, 16, 20, 23], "ㄙˉㄐㄧˉ", [8, 10, 15, 16, 17])
        toneless_ji = head("那位司機到了", [1, 4, 9, 16, 20, 23], "ㄙˉㄐㄧ", [8, 10, 15, 17])
        initial_only = head("那位司機到了", [1, 4, 9, 16, 20, 23], "ㄙˉㄐㄉ", [8, 10, 16, 18])
        text = "那位絲期到了"
        res = self.index.match(text, [full, toneless_ji, initial_only], 6, "z")
        self.assertIsNotNone(res)
        self.assertEqual(res[0]["after"], "司機")
        # 若個人歷史有原詞用法 (O:絲期 >= 1)，詞頻表保護詞必須繼續擋下
        self.index.contexts["O:絲期"] = "1,g9,p9"
        self.assertIsNone(self.index.match(text, [full, toneless_ji, initial_only], 6, "z"))
        del self.index.contexts["O:絲期"]
        # 若雙側佐證未滿 4 日，詞頻表保護詞仍擋下
        self.index.contexts["R:司機到"] = "\t".join(f"{i},g{i},p{i}" for i in range(1, 4))
        self.assertIsNone(self.index.match(text, [full, toneless_ji, initial_only], 6, "z"))

    def test_numbers(self):
        h = head("測試二木的版本", [2, 5, 9, 14, 19, 22, 26], "ㄦˋㄇㄨˋ", [8, 10, 12, 14, 16])
        self.assertEqual(self.index.match("測試二目的版本", [h] * 3, 6, "z")[0]["after"], "二木")
        self.assertIsNone(self.index.match("測試三目的版本", [h] * 3, 6, "z"))
        self.assertIsNone(self.index.match("測試二目的位址", [h] * 3, 6, "z"))


if __name__ == "__main__":
    unittest.main()
