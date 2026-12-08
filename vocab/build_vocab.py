"""Generate the canonical ~3,450-character Japanese + ASCII vocabulary for Sumire HandWrite.

Index 0 is reserved for the CTC <BLANK> token.
Visually identical fullwidth/halfwidth Latin and ASCII symbols are intentionally avoided
so CTC softmax gradients do not split across indistinguishable classes.
"""

from __future__ import annotations

import json
import unicodedata
from pathlib import Path

from vocab.vocab import BLANK_TOKEN, DEFAULT_VOCAB_PATH

# 2010 Revised Joyo Kanji additions (196 chars). Many sit in JIS Level 2 rather than Level 1.
JOYO_2010_ADDITIONS = (
    "挨曖宛嵐畏萎椅彙茨咽淫唄鬱怨媛艶旺岡臆俺"
    "苛牙瓦楷潰諧崖蓋骸柿顎葛釜鎌韓玩伎亀毀畿臼嗅巾僅錦惧串窟熊詣憬稽隙桁拳鍵舷股虎"
    "錮勾梗喉乞傲駒頃痕沙挫采塞埼柵刹拶斬恣摯餌鹿叱嫉腫呪袖羞蹴憧拭尻芯腎須裾凄醒脊戚煎"
    "羨腺詮箋膳狙遡曽爽痩踪捉遜汰唾堆戴誰"
    "旦綻緻酎貼嘲捗椎爪鶴諦溺填妬賭"
    "藤瞳栃頓貪丼那奈梨謎鍋匂虹捻罵剥箸氾汎阪斑眉膝"
    "肘訃阜蔽餅璧蔑哺蜂貌頬睦勃昧枕蜜"
    "冥麺冶弥闇喩湧妖瘍沃拉辣藍璃慄侶瞭瑠呂賂弄籠麓脇"
)

# High-frequency everyday JIS Level 2 / name / food / expression kanji outside JIS Level 1
COMMON_EXTRA_KANJI = (
    "嘘噂繋苺飴葱鮭鮪鯵鯖鰯鯛鰻蛸蟹蝉蛍薔薇櫻澤邊齋廣髙﨑"
    "凛凜煌紬湊葵蓮翠凪翔颯蒼柚楓柊栞琥珀瑛琉碧澪莉紗絆癒"
    "呟噛呑呆咳唸叩吊咆躊躇綺麗馴染喧嘩狡猾痒痺皺禿覗騙髭"
    "餃饅餡醬鰹鱈鱒蝦烏鴉鷹鷲鳩鴨狐狸狼獅豹犀鯨鮫鰐蛙蛇蜘蛛"
    "捗捗捗捗"  # deduplicated below
    "痙攣躊躇曖昧挨拶綺麗喧嘩醤油味噌煎餅蕎麦饂飩珈琲紅茶"
    "珈琲檸檬林檎葡萄苺桃梨柿栗梅桜椿藤萩菊蘭菖蒲"
    "痺痒疼瘡疹膿瘍痣瘤疣"
    "喋囁呟喚叫咆哮吠咽喉喘咳嘔吐唾涎"
    "叩掴掬捏揉捻撫擦掻抉掘捧掲揃揃揃"
    "濡滲澱濾灌漑瀾濤"
    "煌燦爛灼燻燼"
    "釘鋸鋏錐鍬鋤鎌錨"
    "鞄靴紐裾袖襟袴襖障"
    "貰貸借儲貯賄賂"
)


def extract_jis_level1_kanji() -> list[str]:
    """Extract all 2,965 JIS X 0208 Level 1 Kanji (ku 16..47, up to 47-51) via stdlib euc_jp."""
    chars: list[str] = []
    for ku in range(16, 48):
        for ten in range(1, 95):
            if ku == 47 and ten > 51:
                break
            raw = bytes([ku + 0xA0, ten + 0xA0])
            try:
                ch = raw.decode("euc_jp")
            except UnicodeDecodeError:
                continue
            chars.append(ch)
    assert len(chars) == 2965, f"Expected 2965 JIS Level 1 kanji, got {len(chars)}"
    return chars


def build_vocab_dict() -> dict:
    seen: set[str] = set()
    tokens: list[str] = [BLANK_TOKEN]
    categories: dict[str, list[int]] = {}

    def add_category(name: str, chars: list[str]) -> None:
        ids: list[int] = []
        for ch in chars:
            if len(ch) != 1 or ch in seen:
                continue
            # Ensure printable, non-control character
            if unicodedata.category(ch).startswith("C"):
                continue
            seen.add(ch)
            idx = len(tokens)
            tokens.append(ch)
            ids.append(idx)
        categories[name] = ids

    # 1. Hiragana (U+3041 'ぁ' .. U+3094 'ゔ', plus iteration marks)
    hiragana = [chr(cp) for cp in range(0x3041, 0x3095)] + ["ゝ", "ゞ"]
    add_category("hiragana", hiragana)

    # 2. Katakana (U+30A1 'ァ' .. U+30F6 'ヶ', plus choonpu & iteration marks)
    katakana = [chr(cp) for cp in range(0x30A1, 0x30F7)] + ["ー", "ヽ", "ヾ"]
    add_category("katakana", katakana)

    # 3. ASCII Digits & Latin
    digits = [chr(cp) for cp in range(ord("0"), ord("9") + 1)]
    latin_upper = [chr(cp) for cp in range(ord("A"), ord("Z") + 1)]
    latin_lower = [chr(cp) for cp in range(ord("a"), ord("z") + 1)]
    add_category("digits", digits)
    add_category("latin_upper", latin_upper)
    add_category("latin_lower", latin_lower)

    # 4. Japanese-specific punctuation & symbols + ASCII symbols (no visual duplicates)
    jp_symbols = list("。、・「」『』〜…々〆〇〒￥※×÷°℃→←↑↓")
    ascii_symbols = list(".,!?-_/\\:;()[]{}'\"+=*@#%&~$<>|")
    add_category("jp_symbols", jp_symbols)
    add_category("ascii_symbols", ascii_symbols)

    # 5. JIS Level 1 Kanji (2,965)
    jis1 = extract_jis_level1_kanji()
    add_category("kanji_jis1", jis1)

    # 6. Joyo 2010 additions not already in JIS Level 1
    joyo_extra = [ch for ch in JOYO_2010_ADDITIONS if ch not in seen]
    add_category("kanji_joyo_extra", joyo_extra)

    # 7. High-frequency everyday JIS Level 2 / name / food kanji
    common_extra = [ch for ch in COMMON_EXTRA_KANJI if ch not in seen]
    add_category("kanji_common_extra", common_extra)

    return {
        "version": "ja_v1",
        "num_classes": len(tokens),
        "blank_id": 0,
        "category_counts": {k: len(v) for k, v in categories.items()},
        "tokens": tokens,
        "categories": categories,
    }


def main(output_path: Path = DEFAULT_VOCAB_PATH) -> None:
    vocab_dict = build_vocab_dict()
    output_path.write_text(
        json.dumps(vocab_dict, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {output_path} ({vocab_dict['num_classes']} classes incl. <BLANK>)")
    for k, cnt in vocab_dict["category_counts"].items():
        print(f"  {k:20s}: {cnt}")


if __name__ == "__main__":
    main()
