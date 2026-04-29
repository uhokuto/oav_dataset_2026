
import os
import re
import math
import unicodedata
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

INPUT_CSV = "../recipe_filter/pudding_core_recipes.csv"
CANONICAL_MASTER_CSV = "../normalize_ingredname/canonical_master.csv" 


# ============================================================
# 0) Basic text normalization
# ============================================================

KANJI_DIGITS = {"零":0, "〇":0, "一":1, "二":2, "三":3, "四":4, "五":5, "六":6, "七":7, "八":8, "九":9}
KANJI_SMALL_UNITS = {"十":10, "百":100, "千":1000}

AMBIGUOUS_WORDS = {
    "適量", "適宜", "少々", "少量", "少し", "お好み", "お好みで", "好みで", "好きなだけ", "適当", "適",
    "ひとつまみ", "ひと摘み", "あれば", "なくてもよい", "なくてもいい"
}

# Defaults only for unresolved ambiguous quantities after empirical medians
DEFAULT_AMBIG_G = {
    "バニラ系香料": 0.2,
    "シナモン": 0.5,
    "ミント": 1.0,
    "バジル": 1.0,
    "ローズマリー": 1.0,
    "タイム": 1.0,
    "ハーブ": 1.0,
    "レモン汁": 5.0,
    "ラム酒": 5.0,
    "ブランデー": 5.0,
    "キルシュ": 5.0,
    "コアントロー": 5.0,
    "リキュール": 5.0,
    "洋酒": 5.0,
    "白ワイン": 5.0,
    "カラメル": 10.0,
    "カラメルソース": 10.0,
    "バター": 2.0,
    "くるみ": 35.0,
    "アーモンド": 35.0,
}


# ============================================================
# 1) Ingredient rules
#    Density is always used for volume units (ml/l/cc/cup/tbsp/tsp)
#    When spoon/cup behaves better as ingredient-specific bulk density,
#    density values below reflect that bulk-density equivalent.
# ============================================================

INGREDIENT_RULES: Dict[str, Dict[str, float]] = {
    # liquids / semi-liquids
    "水": {"density": 1.00, "cup_ml": 200.0},
    "牛乳": {"density": 1.03, "cup_ml": 200.0},
    "豆乳": {"density": 1.02, "cup_ml": 200.0},
    "クリーム": {"density": 1.00, "cup_ml": 200.0},
    "ヨーグルト": {"density": 1.03, "cup_ml": 200.0, "pack_g": 400.0},
    "クリームチーズ": {"density": 0.95, "cup_ml": 200.0, "pack_g": 200.0},
    "練乳": {"density": 1.30, "cup_ml": 200.0, "tube_g": 120.0, "can_g": 397.0},
    "コンデンスミルク": {"density": 1.30, "cup_ml": 200.0, "tube_g": 120.0, "can_g": 397.0},
    "スキムミルク": {"density": 0.50, "cup_ml": 200.0},
    "ココナッツミルク": {"density": 1.00, "cup_ml": 200.0},
    "ココナッツクリーム": {"density": 1.00, "cup_ml": 200.0},
    "黒蜜": {"density": 1.35, "cup_ml": 200.0},
    "はちみつ": {"density": 1.42, "cup_ml": 200.0},
    "メープルシロップ": {"density": 1.33, "cup_ml": 200.0},
    "ガムシロップ": {"density": 1.15, "cup_ml": 200.0, "piece_g": 13.0},
    "レモン汁": {"density": 1.03, "cup_ml": 200.0},
    "ラム酒": {"density": 0.95, "cup_ml": 200.0},
    "ブランデー": {"density": 0.95, "cup_ml": 200.0},
    "キルシュ": {"density": 0.95, "cup_ml": 200.0},
    "コアントロー": {"density": 0.95, "cup_ml": 200.0},
    "カルーア": {"density": 1.00, "cup_ml": 200.0},
    "リキュール": {"density": 0.95, "cup_ml": 200.0},
    "洋酒": {"density": 0.95, "cup_ml": 200.0},
    "白ワイン": {"density": 0.99, "cup_ml": 200.0},
    "酒かす": {"density": 1.00, "cup_ml": 200.0},

    # sugars / powders / seasonings (bulk-density equivalents)
    "砂糖": {"density": 0.60, "cup_ml": 200.0},  # 15ml tbsp -> 9g
    "ココア": {"density": 0.40, "cup_ml": 200.0},
    "コーヒー": {"density": 0.40, "cup_ml": 200.0},  # instant coffee
    "紅茶": {"density": 0.133, "cup_ml": 200.0},
    "抹茶": {"density": 0.40, "cup_ml": 200.0},
    "シナモン": {"density": 0.40, "cup_ml": 200.0},
    "きな粉": {"density": 0.40, "cup_ml": 200.0},
    "ごま": {"density": 0.60, "cup_ml": 200.0},
    "くるみ": {"density": 0.467, "cup_ml": 200.0, "tbsp_g": 7.0, "tsp_g": 2.3},
    "アーモンド": {"density": 0.533, "cup_ml": 200.0, "tbsp_g": 8.0, "tsp_g": 2.7},
    "ゼラチン": {"density": 0.50, "cup_ml": 200.0, "packet_g": 5.0, "sheet_g": 2.5},
    "寒天": {"density": 0.40, "cup_ml": 200.0, "packet_g": 4.0},
    "アガー": {"density": 0.53, "cup_ml": 200.0, "packet_g": 8.0},

    # fats / solids
    "卵": {"piece_g": 50.0},
    "バター": {"density": 0.80, "cup_ml": 200.0, "piece_g": 10.0},
    "豆腐": {"density": 1.00, "cup_ml": 200.0, "piece_g": 150.0, "pack_g": 150.0},
    "かぼちゃ": {"density": 0.80, "cup_ml": 200.0, "piece_g": 100.0},
    "さつまいも": {"density": 0.80, "cup_ml": 200.0, "piece_g": 150.0},
    "いちご": {"density": 0.75, "cup_ml": 200.0, "piece_g": 15.0},
    "バナナ": {"density": 0.95, "cup_ml": 200.0, "piece_g": 100.0},
    "レモン": {"piece_g": 100.0},
    "チョコレート": {"density": 0.67, "cup_ml": 200.0, "piece_g": 5.0, "bar_g": 50.0},
    "バニラアイス": {"density": 0.55, "cup_ml": 200.0, "piece_g": 140.0},

    # flavorings / herbs
    "バニラ系香料": {"density": 0.80, "cup_ml": 200.0, "drop_g": 0.05},
    "ミント": {"density": 0.067, "cup_ml": 200.0, "piece_g": 1.0},
    "バジル": {"density": 0.067, "cup_ml": 200.0, "piece_g": 1.0},
    "ローズマリー": {"density": 0.067, "cup_ml": 200.0, "piece_g": 1.0},
    "タイム": {"density": 0.067, "cup_ml": 200.0, "piece_g": 1.0},
    "ハーブ": {"density": 0.067, "cup_ml": 200.0, "piece_g": 1.0},

    # caramel
    "カラメル": {"density": 1.25, "cup_ml": 200.0},
    "カラメルソース": {"density": 1.25, "cup_ml": 200.0},
}

TBSP_ML = 15.0
TSP_ML = 5.0
CUP_ML_DEFAULT = 200.0

# ============================================================
# 2) Canonical master lookup
# ============================================================

def zenkaku_to_hankaku(s: str) -> str:
    return unicodedata.normalize("NFKC", str(s))

def strip_symbols(s: str) -> str:
    s = s.strip()
    s = re.sub(r"^[\s\*※■□▲△◆◇○◯◎●★☆♪→↑↓←┌└・:：!！~〜\-－―]+", "", s)
    s = re.sub(r"[\s\*※■□▲△◆◇○◯◎●★☆♪→↑↓←┌└・:：!！~〜\-－―]+$", "", s)
    return s.strip()

def hira_to_kata(s: str) -> str:
    out = []
    for ch in s:
        code = ord(ch)
        if 0x3041 <= code <= 0x3096:
            out.append(chr(code + 0x60))
        else:
            out.append(ch)
    return "".join(out)

def normalize_name_text(s: str) -> str:
    s = zenkaku_to_hankaku(str(s))
    s = strip_symbols(s)
    s = s.replace("（", "(").replace("）", ")")
    s = re.sub(r"\([^)]*\)", "", s)
    s = s.replace("　", " ").strip()
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"(好みで|お好みで|省略可|でも可|でもok|でもOK|後から加える分|飾り用|トッピング用|カラメル用|型用|型にぬる用|型塗り用|仕上げ用)$", "", s, flags=re.IGNORECASE)
    return s.strip()

def normalize_key(s: str) -> str:
    s = normalize_name_text(s)
    s = hira_to_kata(s)
    s = re.sub(r"\s+", "", s)
    return s

def load_canonical_master(path: Path) -> Tuple[set, Dict[str, str]]:
    
    df = pd.read_csv(path)
    need = {"canonical_name", "core_flag", "extended_flag"}
    missing = need - set(df.columns)
    if missing:
        raise ValueError(f"canonical_master.csv is missing columns: {missing}")
    if "blacklist_flag" not in df.columns:
        df["blacklist_flag"] = 0
    if "raw_count" not in df.columns:
        df["raw_count"] = 0
    if "recipe_count" not in df.columns:
        df["recipe_count"] = 0

    use_df = df[((df["core_flag"].fillna(0) == 1) | (df["extended_flag"].fillna(0) == 1)) & (df["blacklist_flag"].fillna(0) == 0)].copy()
    use_df = use_df.sort_values(["raw_count", "recipe_count", "canonical_name"], ascending=[False, False, True])
    use_ingredients = set(use_df["canonical_name"].dropna().astype(str).str.strip())

    key_to_canonical: Dict[str, str] = {}
    for _, row in use_df.iterrows():
        canonical = str(row["canonical_name"]).strip()
        if not canonical:
            continue
        keys = {normalize_key(canonical)}
        for col in ["raw_variants", "normalized_variant_keys", "example_variants"]:
            val = str(row.get(col, "") or "")
            if not val.strip():
                continue
            for p in [re.sub(r"\(\d+\)$", "", x.strip()) for x in val.split("|") if x.strip()]:
                keys.add(normalize_key(p) if col != "normalized_variant_keys" else p.strip())
        for k in keys:
            if k and k not in key_to_canonical:
                key_to_canonical[k] = canonical
    return use_ingredients, key_to_canonical

USE_INGREDIENTS, MASTER_KEY_LOOKUP = load_canonical_master(CANONICAL_MASTER_CSV)

# ============================================================
# 3) Ingredient text split
# ============================================================

def split_outside_parentheses(s: str) -> List[str]:
    if pd.isna(s):
        return []
    s = str(s).replace("\r", "\n")
    # bullets to newlines only; commas are used as item separators in this dataset
    s = re.sub(r"[\u2022•●◯○◎■□◆◇▲△★☆※]", "\n", s)
    parts, buf, level = [], [], 0
    for ch in s:
        if ch == "," and level == 0:
            item = "".join(buf).strip()
            if item:
                parts.append(item)
            buf = []
            continue
        if ch in "（(":
            level += 1
        elif ch in "）)":
            level = max(0, level - 1)
        buf.append(ch)
    if buf:
        item = "".join(buf).strip()
        if item:
            parts.append(item)
    return [p for p in parts if p]

def split_name_and_quantity(item: str) -> Tuple[str, str]:
    item = str(item).strip()
    item = strip_symbols(item)
    spans = list(re.finditer(r"[\(（]([^\)）]*)[\)）]", item))
    if not spans:
        return normalize_name_text(item), ""
    last = spans[-1]
    quantity = last.group(1).strip()
    name = item[:last.start()].strip()
    return normalize_name_text(name), zenkaku_to_hankaku(quantity).strip()

def canonicalize_name(raw_name: str) -> Optional[str]:
    name = normalize_name_text(raw_name)
    if not name:
        return None
    key = normalize_key(name)
    return MASTER_KEY_LOOKUP.get(key)

# ============================================================
# 4) Quantity normalization
#    Based on older logic + uploaded norm_qu.py ideas, expanded
# ============================================================

def normalize_quantity_text(q: str) -> str:
    q = zenkaku_to_hankaku(str(q)).lower().strip()
    q = q.replace("（", "(").replace("）", ")")
    q = q.replace("ヶ", "個").replace("ケ", "個")
    q = q.replace("コ", "個").replace("こ", "個").replace("つ", "個")
    q = q.replace("cc", "ml").replace("ｃｃ", "ml").replace("ｍｌ", "ml").replace("ｍl", "ml")
    q = q.replace("ℓ", "l").replace("ｌ", "l").replace("Ｌ", "l")
    q = q.replace("大匙", "大さじ").replace("おおさじ", "大さじ").replace("大さじ匙", "大さじ")
    q = q.replace("小匙", "小さじ").replace("こさじ", "小さじ")
    q = q.replace("cup", "カップ").replace("c ", "カップ ").replace("1c", "1カップ")
    q = q.replace("㌘", "g").replace("グラム", "g")
    q = q.replace("キログラム", "kg").replace("ミリグラム", "mg")
    q = q.replace("ミリリットル", "ml").replace("リットル", "l")
    q = q.replace("パック", "パック").replace("箱", "箱").replace("缶", "缶").replace("本分", "本")
    q = q.replace("滴分", "滴")
    # shorthand spoon notations
    q = re.sub(r"(?<![ぁ-んァ-ン])大(?=\d)", "大さじ", q)
    q = re.sub(r"(?<![ぁ-んァ-ン])小(?=\d)", "小さじ", q)
    q = q.replace("れんげ大", "大さじ")
    q = q.replace("大さじ杯", "大さじ").replace("小さじ杯", "小さじ")
    q = q.replace("大さじ ", "大さじ").replace("小さじ ", "小さじ")
    q = q.replace("1半", "1.5")
    q = q.replace("半分", "1/2").replace("半", "1/2")
    q = q.replace("1と1/2", "1.5").replace("1 と 1/2", "1.5").replace("１と1/2", "1.5")
    q = q.replace("1/2個", "0.5個").replace("1/2本", "0.5本").replace("1/2袋", "0.5袋").replace("1/2箱", "0.5箱")
    q = q.replace("〜", "~").replace("～", "~")
    q = q.replace("強", "").replace("弱", "")
    q = q.replace("程度", "").replace("ぐらい", "").replace("くらい", "").replace("位", "")
    q = q.replace("約", "")
    q = q.replace("分", "")
    q = q.replace("(", " ").replace(")", " ")
    q = re.sub(r"\s+", " ", q).strip()
    return q

def contains_ambiguous_word(q: str) -> bool:
    q2 = normalize_quantity_text(q)
    return any(w.lower() in q2 for w in AMBIGUOUS_WORDS)

def kanji_number_to_int(text: str) -> Optional[int]:
    text = text.strip()
    if not text:
        return None
    if re.fullmatch(r"\d+", text):
        return int(text)
    total = 0
    current = 0
    has_any = False
    for ch in text:
        if ch in KANJI_DIGITS:
            current = KANJI_DIGITS[ch]
            has_any = True
        elif ch in KANJI_SMALL_UNITS:
            unit = KANJI_SMALL_UNITS[ch]
            if current == 0:
                current = 1
            total += current * unit
            current = 0
            has_any = True
        else:
            return None
    total += current
    return total if has_any else None

def parse_fraction_token(token: str) -> Optional[float]:
    token = token.strip()
    if re.fullmatch(r"\d+(\.\d+)?", token):
        return float(token)
    k = kanji_number_to_int(token)
    if k is not None:
        return float(k)
    return None

def extract_explicit_gram_if_embedded(q: str) -> Optional[float]:
    q2 = normalize_quantity_text(q)
    # examples: 1パック 500g / 395ml1缶 / 130~150g(約1本分)
    m = re.search(r"(\d+(?:\.\d+)?)\s*g", q2)
    if m:
        return float(m.group(1))
    m = re.search(r"(\d+(?:\.\d+)?)\s*kg", q2)
    if m:
        return float(m.group(1)) * 1000.0
    m = re.search(r"(\d+(?:\.\d+)?)\s*mg", q2)
    if m:
        return float(m.group(1)) / 1000.0
    return None

def parse_quantity_value(q: str) -> Tuple[Optional[float], str]:
    """
    Returns (numeric_value, parse_mode)
    parse_mode: exact / range_avg / ambiguous / unknown
    """
    q = normalize_quantity_text(q)
    if not q:
        return None, "unknown"
    if contains_ambiguous_word(q):
        return None, "ambiguous"

    # explicit ranges: 2~3 / 2-3 / 2、3
    m = re.search(r"(\d+(?:\.\d+)?)\s*(?:~|-|/|、|,)\s*(\d+(?:\.\d+)?)", q)
    if m:
        return (float(m.group(1)) + float(m.group(2))) / 2.0, "range_avg"

    # X分のY or Y/X
    m = re.search(r"([一二三四五六七八九十百千\d]+)分の([一二三四五六七八九十百千\d]+)", q)
    if m:
        den = parse_fraction_token(m.group(1))
        num = parse_fraction_token(m.group(2))
        if den and num is not None:
            return num / den, "exact"

    m = re.search(r"(\d+)\s*/\s*(\d+)", q)
    if m:
        den = float(m.group(2))
        if den != 0:
            return float(m.group(1)) / den, "exact"

    # convert common kanji numerals
    def repl_kanji(m):
        k = kanji_number_to_int(m.group(0))
        return str(k) if k is not None else m.group(0)

    q2 = re.sub(r"[零〇一二三四五六七八九十百千]+", repl_kanji, q)

    # values like 1.5 or 2
    vals = re.findall(r"\d+(?:\.\d+)?", q2)
    if len(vals) == 1:
        return float(vals[0]), "exact"

    # "1個半" after normalization may become "1個1/2"
    m = re.search(r"(\d+(?:\.\d+)?)\s*個\s*(\d+)\s*/\s*(\d+)", q2)
    if m:
        return float(m.group(1)) + float(m.group(2)) / float(m.group(3)), "exact"

    # standalone 1/2 etc
    m = re.fullmatch(r"\s*(\d+)\s*/\s*(\d+)\s*", q2)
    if m and float(m.group(2)) != 0:
        return float(m.group(1)) / float(m.group(2)), "exact"

    # no numeric
    return None, "unknown"

def detect_unit(q: str) -> Optional[str]:
    q = normalize_quantity_text(q)
    # specific explicit unit in embedded annotation should still be found
    if "パック" in q:
        return "パック"
    if "袋" in q:
        return "袋"
    if "箱" in q:
        return "箱"
    if "缶" in q:
        return "缶"
    if "本" in q:
        return "本"
    if "枚" in q:
        return "枚"
    if "滴" in q:
        return "滴"
    if "個" in q:
        return "個"
    if "大さじ" in q or re.fullmatch(r"大", q):
        return "大さじ"
    if "小さじ" in q or re.fullmatch(r"小", q):
        return "小さじ"
    if "カップ" in q:
        return "カップ"
    if "kg" in q:
        return "kg"
    if "mg" in q:
        return "mg"
    if re.search(r"(?<!k)(?<!m)g", q):
        return "g"
    if "ml" in q:
        return "ml"
    if re.search(r"(?<!m)l", q):
        return "l"
    return None

# ============================================================
# 5) Gram conversion
# ============================================================

def get_rule(canonical: str) -> Dict[str, float]:
    # map some canonical variants to shared rule bases
    direct = INGREDIENT_RULES.get(canonical)
    if direct:
        return direct
    # fallbacks
    if canonical in {"プレーンヨーグルト"}:
        return INGREDIENT_RULES.get("ヨーグルト", {})
    if canonical in {"純生クリーム", "ホイップクリーム", "生クリーム"}:
        return INGREDIENT_RULES.get("クリーム", {})
    if canonical in {"練乳", "コンデンスミルク"}:
        return INGREDIENT_RULES.get("練乳", {})
    if canonical in {"インスタントコーヒー"}:
        return INGREDIENT_RULES.get("コーヒー", {})
    if canonical in {"ココアパウダー"}:
        return INGREDIENT_RULES.get("ココア", {})
    if canonical in {"粉ゼラチン", "ゼラチンパウダー", "板ゼラチン"}:
        return INGREDIENT_RULES.get("ゼラチン", {})
    if canonical in {"粉寒天"}:
        return INGREDIENT_RULES.get("寒天", {})
    if canonical in {"ガムシロップ", "カラメルタブレット"}:
        return INGREDIENT_RULES.get("ガムシロップ", {})
    return {}

def volume_to_grams(rule: Dict[str, float], ml: float) -> Optional[float]:
    density = rule.get("density")
    if density is None:
        return None
    return ml * density

def convert_to_grams(canonical: str, value: Optional[float], unit: Optional[str], quantity_raw: str) -> Tuple[Optional[float], str]:
    """
    Returns (grams, convert_mode)
    convert_mode: exact / estimated_from_rule / unresolved
    """
    # if quantity text contains explicit g, prefer it
    embedded_g = extract_explicit_gram_if_embedded(quantity_raw)
    if embedded_g is not None:
        return embedded_g, "exact_embedded_g"

    if value is None:
        return None, "unresolved"

    rule = get_rule(canonical)

    if unit is None:
        # implicit piece-like cases
        if "piece_g" in rule:
            return value * rule["piece_g"], "estimated_from_rule"
        return None, "unresolved"

    if unit == "g":
        return value, "exact"
    if unit == "kg":
        return value * 1000.0, "exact"
    if unit == "mg":
        return value / 1000.0, "exact"

    # all volume notations explicitly use density
    if unit == "ml":
        g = volume_to_grams(rule, value)
        return (g, "estimated_from_rule") if g is not None else (None, "unresolved")
    if unit == "l":
        g = volume_to_grams(rule, value * 1000.0)
        return (g, "estimated_from_rule") if g is not None else (None, "unresolved")
    if unit == "大さじ":
        g = volume_to_grams(rule, value * TBSP_ML)
        return (g, "estimated_from_rule") if g is not None else (None, "unresolved")
    if unit == "小さじ":
        g = volume_to_grams(rule, value * TSP_ML)
        return (g, "estimated_from_rule") if g is not None else (None, "unresolved")
    if unit == "カップ":
        cup_ml = rule.get("cup_ml", CUP_ML_DEFAULT)
        g = volume_to_grams(rule, value * cup_ml)
        return (g, "estimated_from_rule") if g is not None else (None, "unresolved")

    if unit in {"個", "本", "枚"}:
        if "piece_g" in rule:
            return value * rule["piece_g"], "estimated_from_rule"
        if "bar_g" in rule and unit in {"本", "枚"}:
            return value * rule["bar_g"], "estimated_from_rule"
        return None, "unresolved"

    if unit in {"袋", "パック", "箱", "缶"}:
        key_map = {"袋":"packet_g", "パック":"pack_g", "箱":"box_g", "缶":"can_g"}
        k = key_map[unit]
        if k in rule:
            return value * rule[k], "estimated_from_rule"
        # fallback to piece_g if that is how packages are treated
        if "piece_g" in rule and unit in {"パック", "箱"}:
            return value * rule["piece_g"], "estimated_from_rule"
        return None, "unresolved"

    if unit == "滴":
        if "drop_g" in rule:
            return value * rule["drop_g"], "estimated_from_rule"
        return None, "unresolved"

    return None, "unresolved"

# ============================================================
# 6) Empirical median fallback
# ============================================================

def build_empirical_medians(explicit_df: pd.DataFrame) -> Dict[str, float]:
    if explicit_df.empty:
        return {}
    med = explicit_df.groupby("canonical_name")["grams"].median().dropna()
    return med.to_dict()

def estimate_ambiguous_grams(canonical: str, empirical_medians: Dict[str, float]) -> Tuple[Optional[float], str]:
    if canonical in empirical_medians:
        return empirical_medians[canonical], "estimated_from_empirical_median"
    if canonical in DEFAULT_AMBIG_G:
        return DEFAULT_AMBIG_G[canonical], "estimated_from_default"
    return None, "unresolved"

# ============================================================
# 7) Main parsing
# ============================================================

def parse_recipe_ingredients(row: pd.Series) -> List[dict]:
    out = []
    items = split_outside_parentheses(row["ingredients_combined"])
    for item in items:
        raw_name, raw_quantity = split_name_and_quantity(item)
        canonical = canonicalize_name(raw_name)
        if canonical is None:
            continue

        q_norm = normalize_quantity_text(raw_quantity)
        ambiguous_word = contains_ambiguous_word(q_norm)
        value, parse_mode = parse_quantity_value(q_norm)
        unit = detect_unit(q_norm)
        grams, convert_mode = convert_to_grams(canonical, value, unit, q_norm)

        out.append({
            "recipe_id": row["recipe_id"],
            "title": row.get("title", ""),
            "raw_item": item,
            "raw_name": raw_name,
            "canonical_name": canonical,
            "raw_quantity": raw_quantity,
            "quantity_norm": q_norm,
            "ambiguous_word": ambiguous_word,
            "value": value,
            "unit": unit,
            "grams": grams,
            "parse_mode": parse_mode,
            "convert_mode": convert_mode,
        })
    return out

def main():
    df = pd.read_csv(INPUT_CSV)
    required = {"recipe_id", "title", "ingredients_combined"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    rows = []
    for _, row in df.iterrows():
        rows.extend(parse_recipe_ingredients(row))

    long_df = pd.DataFrame(rows)
    if long_df.empty:
        long_df.to_csv(OUTPUT_DIR / "pudding_amounts_long.csv", index=False, encoding="utf-8-sig")
        return

    # explicit grams for empirical medians
    explicit_df = long_df[long_df["grams"].notna()].copy()
    medians = build_empirical_medians(explicit_df)

    # final gram decision
    grams_final = []
    grams_mode_final = []
    estimated_flag = []

    for _, r in long_df.iterrows():
        g = r["grams"]
        if pd.notna(g):
            grams_final.append(float(g))
            grams_mode_final.append(r["convert_mode"])
            estimated_flag.append(0 if str(r["convert_mode"]).startswith("exact") else 1)
            continue

        g2, mode2 = estimate_ambiguous_grams(str(r["canonical_name"]), medians)
        grams_final.append(g2)
        grams_mode_final.append(mode2)
        estimated_flag.append(1 if g2 is not None else np.nan)

    long_df["grams_final"] = grams_final
    long_df["grams_mode_final"] = grams_mode_final
    long_df["estimated_flag"] = estimated_flag

    # ratio within recipe
    total_by_recipe = long_df.groupby("recipe_id")["grams_final"].sum(min_count=1).rename("recipe_total_g")
    long_df = long_df.merge(total_by_recipe, on="recipe_id", how="left")
    long_df["ratio"] = np.where(
        (long_df["recipe_total_g"].notna()) & (long_df["recipe_total_g"] > 0) & (long_df["grams_final"].notna()),
        long_df["grams_final"] / long_df["recipe_total_g"],
        np.nan,
    )

    # outputs
    long_df.to_csv("pudding_amounts_long.csv", index=False, encoding="utf-8-sig")

    summary = (
        long_df.groupby("canonical_name", dropna=False)
        .agg(
            records=("canonical_name", "count"),
            explicit_grams=("grams", lambda s: int(pd.Series(s).notna().sum())),
            final_grams=("grams_final", lambda s: int(pd.Series(s).notna().sum())),
            median_final_g=("grams_final", lambda s: float(pd.Series(s).median()) if pd.Series(s).notna().any() else np.nan),
        )
        .reset_index()
        .sort_values(["records", "canonical_name"], ascending=[False, True])
    )
    summary.to_csv("pudding_amounts_summary.csv", index=False, encoding="utf-8-sig")

    unresolved = long_df[long_df["grams_final"].isna()].copy()
    unresolved.to_csv("pudding_amounts_unresolved.csv", index=False, encoding="utf-8-sig")

    # BoW from whitelist-hit, gram-normalized long table
    bow_source = long_df[long_df["grams_final"].notna()].copy()
    if not bow_source.empty:
        bow = (
            bow_source.pivot_table(
                index="recipe_id",
                columns="canonical_name",
                values="grams_final",
                aggfunc="sum",
                fill_value=0.0,
            )
            .reset_index()
        )
        title_map = df[["recipe_id", "title"]].drop_duplicates(subset=["recipe_id"])
        bow = title_map.merge(bow, on="recipe_id", how="right")
    else:
        bow = pd.DataFrame(columns=["recipe_id", "title"])
    bow.to_csv("pudding_amounts_bow.csv", index=False, encoding="utf-8-sig")

    # Recipes present in filtered input but absent from BoW
    input_recipe_ids = set(df["recipe_id"].astype(str))
    bow_recipe_ids = set(bow["recipe_id"].astype(str)) if not bow.empty else set()
    missing_ids = input_recipe_ids - bow_recipe_ids
    missing_recipes = df[df["recipe_id"].astype(str).isin(missing_ids)].copy()
    keep_cols = [c for c in ["recipe_id", "title", "ingredients_combined", "analysis_bucket", "blacklist_hits", "hybrid_hits"] if c in missing_recipes.columns]
    missing_recipes = missing_recipes[keep_cols].drop_duplicates(subset=["recipe_id"])
    missing_recipes.to_csv("pudding_missing_recipes.csv", index=False, encoding="utf-8-sig")

if __name__ == "__main__":
    main()
