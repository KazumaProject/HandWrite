"""CC0 Japanese IME phrase corpus & hard-confusion curriculum generator.

Provides realistic smartphone handwriting targets across:
- Everyday Japanese chat & polite expressions
- Locations, names, stations, dates, numbers, mixed Latin/symbols
- Visually confusable Japanese/ASCII pairs (ロ/口, カ/力, ー/一, ツ/シ/ソ/ン, 0/O/〇, 1/l/I)
- Uniform full-vocabulary sampling so all 3,355 classes are well-trained
"""

from __future__ import annotations

import random
from pathlib import Path

from vocab import Vocab

# Curated CC0 smartphone IME phrases & everyday expressions
BUILTIN_IME_PHRASES: tuple[str, ...] = (
    # Greetings & daily chat
    "おはよう", "おはようございます", "こんにちは", "こんばんは", "おやすみ",
    "ありがとう", "ありがとうございます", "すみません", "ごめんなさい", "お疲れ様です",
    "よろしくお願いします", "失礼します", "了解です", "承知しました", "大丈夫です",
    "確認しました", "連絡ありがとう", "また明日", "気をつけて", "頑張って",
    "今向かっています", "少し遅れます", "到着しました", "準備完了", "助かります",
    "おめでとう", "楽しかった", "美味しかった", "すごいです", "本当ですか",
    "どうしたの", "何時にする", "どこにいる", "もうすぐ着く", "待ってるね",
    "今日は晴れ", "明日は雨", "週末の予定", "天気予報", "気温が高い",
    "電車が遅れた", "バスに乗る", "歩いて行く", "車で行こう", "自転車通勤",
    # Work & messaging
    "会議の時間", "資料を作成", "添付ファイル", "修正しました", "更新済み",
    "締め切りは金曜", "進捗報告", "議事録共有", "日程調整", "見積書送付",
    "プロジェクト", "スケジュール", "ミーティング", "デザイン案", "レビュー依頼",
    "開発環境", "テスト通過", "リリース準備", "バグ修正", "最適化完了",
    "手書き入力", "日本語変換", "軽量モデル", "高速認識", "完全オフライン",
    # Places, stations, names
    "東京都渋谷区", "新宿駅", "東京駅", "品川駅", "横浜駅", "大阪府大阪市",
    "京都府京都市", "北海道札幌市", "福岡県福岡市", "愛知県名古屋市", "沖縄県那覇市",
    "佐藤さん", "鈴木さん", "高橋さん", "田中さん", "渡辺さん", "伊藤さん",
    "山本さん", "中村さん", "小林さん", "加藤さん", "吉田さん", "山田さん",
    # Food & shopping
    "ラーメン", "カレーライス", "お寿司", "うどん", "そば", "焼き肉",
    "コーヒー", "紅茶", "緑茶", "サンドイッチ", "ハンバーガー", "パスタ",
    "スーパーで買う", "コンビニ寄る", "牛乳と卵", "パンとバター", "りんご",
    "いちご", "みかん", "バナナ", "チョコレート", "アイスクリーム",
    # Mixed numbers, dates, Latin, symbols
    "100円", "500円", "1280円", "30%OFF", "2026年12月", "10時30分",
    "12:30", "18:00", "24時間", "365日", "1週間", "2ヶ月",
    "ver.1.0", "v2.5", "Wi-Fi", "USB-C", "Android", "Linux",
    "Python", "C++", "GitHub", "OSS", "API", "JSON", "AIモデル",
    "OK!", "NG?", "Hello", "Thanks!", "TODO:", "memo", "test_01",
    "〒100-0001", "TEL:03-1234", "No.1", "A+B=C", "1+2=3", "50×2=100",
    "25℃", "36.5℃", "50%", "¥1000", "→次へ", "←戻る",
    "「はい」", "『日本語』", "(仮)", "[完了]", "A/Bテスト", "Q&A",
    # Joyo & everyday Level-2 kanji in realistic context
    "誰ですか", "鍵を忘れた", "椅子に座る", "味噌ラーメン", "お餅を食べる",
    "綺麗な景色", "挨拶をする", "曖昧な返事", "鬱陶しい雨", "鍋料理",
    "枕が高い", "靴紐を結ぶ", "嘘みたい", "噂を聞いた", "虹が出た",
    "謎が解けた", "肘と膝", "頬が赤い", "蜂蜜レモン", "醤油と味噌",
)

# Visually confusable character groups — sampled explicitly so the model learns sharp boundaries!
CONFUSABLE_GROUPS: tuple[str, ...] = (
    "ロ口", "カ力", "ー一", "ニ二", "ハ八", "タ夕", "エ工", "ト卜",
    "ツシソン", "シツ", "ソン", "ノメヌ", "クケタ", "ワウフ", "コヨユ",
    "あめぬ", "わねれ", "るろ", "はほま", "さき", "ちさ", "つっ", "やゃ",
    "0O〇o", "1lI|", "2Z", "5S", "6b", "8B", "9gq", "UVuv", "Cc", "Pp",
    "大小太犬", "天夫矢失", "木本未末", "日白目自", "人入八", "土士干王玉",
    "千干于", "石右左", "待持特時", "清晴精請", "議儀義犠", "微徴徹撤",
    "。", "、", "・", ".", ",", "-", "_", "ー", "一",
)


class TextCurriculumSampler:
    """Samples training strings balancing realistic IME phrases, confusables, and all 3,355 chars."""

    def __init__(self, vocab: Vocab, extra_corpus_path: Path | None = None) -> None:
        self.vocab = vocab
        self.all_chars = vocab.all_chars()
        self.hiragana = [vocab.tokens[i] for i in vocab.categories.get("hiragana", [])]
        self.katakana = [vocab.tokens[i] for i in vocab.categories.get("katakana", [])]
        self.kanji = [
            vocab.tokens[i]
            for cat in ("kanji_jis1", "kanji_joyo_extra", "kanji_common_extra")
            for i in vocab.categories.get(cat, [])
        ]
        self.ascii_alnum = [
            vocab.tokens[i]
            for cat in ("digits", "latin_upper", "latin_lower")
            for i in vocab.categories.get(cat, [])
        ]
        self.symbols = [
            vocab.tokens[i]
            for cat in ("jp_symbols", "ascii_symbols")
            for i in vocab.categories.get(cat, [])
        ]

        self.phrases: list[str] = [p for p in BUILTIN_IME_PHRASES if vocab.can_encode(p)]
        if extra_corpus_path is not None and extra_corpus_path.is_file():
            for line in extra_corpus_path.read_text(encoding="utf-8").splitlines():
                s = line.strip()
                if 1 <= len(s) <= 12 and vocab.can_encode(s):
                    self.phrases.append(s)

        self.confusables: list[str] = [
            "".join(ch for ch in grp if ch in vocab.char_to_id)
            for grp in CONFUSABLE_GROUPS
        ]
        self.confusables = [g for g in self.confusables if g]

    def sample_single(self, rng: random.Random) -> str:
        """Sample a single character with balanced script coverage across all 3,355 classes."""
        r = rng.random()
        if r < 0.62:
            # Uniform across all kanji so every JIS1 + Joyo kanji is seen often!
            return rng.choice(self.kanji)
        if r < 0.78:
            return rng.choice(self.hiragana)
        if r < 0.88:
            return rng.choice(self.katakana)
        if r < 0.95:
            return rng.choice(self.ascii_alnum)
        return rng.choice(self.symbols)

    def sample_sequence(self, rng: random.Random, min_len: int = 2, max_len: int = 7) -> str:
        """Sample a multi-character target string mixing IME phrases, confusables, and full-vocab runs."""
        r = rng.random()
        if r < 0.30 and self.phrases:
            phrase = rng.choice(self.phrases)
            if len(phrase) > max_len:
                start = rng.randint(0, len(phrase) - max_len)
                length = rng.randint(min_len, max_len)
                return phrase[start : start + length]
            if len(phrase) >= min_len:
                return phrase

        length = rng.randint(min_len, max_len)
        if r < 0.42 and self.confusables:
            grp = rng.choice(self.confusables)
            return "".join(rng.choice(grp) for _ in range(min(length, 5)))

        if r < 0.72:
            # Realistic mixed Japanese sequence (kanji + okurigana / katakana / punctuation)
            out: list[str] = []
            for i in range(length):
                p = rng.random()
                if p < 0.55:
                    out.append(rng.choice(self.kanji))
                elif p < 0.82:
                    out.append(rng.choice(self.hiragana))
                elif p < 0.94:
                    out.append(rng.choice(self.katakana))
                else:
                    out.append(rng.choice(self.symbols))
            return "".join(out)

        if r < 0.86:
            # Pure random full-vocab sequence (guarantees zero blind spots on rare kanji)
            return "".join(rng.choice(self.all_chars) for _ in range(length))

        # Alphanumeric / mixed code / numeric sequence
        pool = self.ascii_alnum + self.symbols
        return "".join(rng.choice(pool) for _ in range(length))
