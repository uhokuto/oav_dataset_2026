import os
import re
import unicodedata
from typing import Iterable, List, Tuple

import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# 1) フィルタ済みレシピ集合（このCSVを対象レシピの母集合として使う）
FILTERED_RECIPE_AMOUNT_CSV = os.path.join(
    BASE_DIR,
    "..",
    "compound_scraping",
    "recipe_oav_feature_tables",
    "pudding_amounts_bow_whitelist_only_white_ratio_ge_08_best_effort.csv",
)

# 2) 手順テキストを含むCSV
RECIPE_TEXT_CSV = os.path.join(
    BASE_DIR,
    "..",
    "recipe_filter",
    "pudding_core_recipes.csv",
)

OUTPUT_DIR = BASE_DIR
ENCODING = "utf-8-sig"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# -----------------------------
# 工程語彙
# -----------------------------
BAKE_KEYWORDS = ["焼く", "焼き", "オーブン", "トースター"]
STEAM_KEYWORDS = ["蒸す", "蒸し", "蒸し器", "湯せん", "湯煎"]
COOL_KEYWORDS = ["冷やす", "冷ます", "冷蔵庫", "冷蔵", "冷凍"]
HEAT_KEYWORDS = ["火にかける", "加熱", "温める", "煮る", "沸騰", "沸かす", "鍋にかける", "火にかけ"]
CARAMEL_KEYWORDS = ["カラメル", "キャラメル", "焦がす", "煮詰める", "焼き色", "こんがり", "色づく", "茶色"]

PROCESS_KEYWORDS = {
    "bake": BAKE_KEYWORDS,
    "steam": STEAM_KEYWORDS,
    "cool": COOL_KEYWORDS,
    "heat": HEAT_KEYWORDS,
    "caramel_process": CARAMEL_KEYWORDS,
}

# -----------------------------
# 素材グループ定義
# ※ フィルタ済みBOWファイルの列名に合わせる
# -----------------------------
EGG_COLS = ["卵"]
DAIRY_COLS = ["牛乳", "クリーム", "スキムミルク", "ヨーグルト", "ココナッツミルク", "ココナッツクリーム"]
SOY_COLS = ["豆乳", "豆腐", "きな粉"]
GELLING_AGENT_COLS = ["ゼラチン", "寒天", "アガー"]
SWEETENER_COLS = ["砂糖", "はちみつ", "メープルシロップ", "黒蜜"]
SUGAR_ONLY_COLS = ["砂糖"]


def normalize_text(s) -> str:
    if s is None:
        return ""
    s = str(s)
    s = unicodedata.normalize("NFKC", s)
    s = s.replace("\xa0", " ")
    s = re.sub(r"[\r\n\t]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def split_steps(text: str) -> List[str]:
    if not isinstance(text, str) or not text.strip():
        return []
    text = normalize_text(text)
    text = re.sub(r"【アレンジ】.*", "", text)
    parts = re.split(r"\s*>\s*|\n|。", text)
    return [p.strip() for p in parts if p.strip()]


def has_any_keyword(text: str, keywords: Iterable[str]) -> int:
    return int(any(k in text for k in keywords))


def detect_process_flags(steps: List[str]) -> Tuple[dict, List[dict]]:
    joined = " ".join(steps)
    flags = {f"{k}_flag": has_any_keyword(joined, kws) for k, kws in PROCESS_KEYWORDS.items()}

    matched_rows = []
    for step in steps:
        for proc, kws in PROCESS_KEYWORDS.items():
            if any(k in step for k in kws):
                matched_rows.append({"process": proc, "matched_step": step})
    return flags, matched_rows


def safe_numeric_col(df: pd.DataFrame, col: str) -> pd.Series:
    if col in df.columns:
        return pd.to_numeric(df[col], errors="coerce").fillna(0.0)
    return pd.Series(0.0, index=df.index, dtype=float)


def sum_cols(df: pd.DataFrame, cols: List[str]) -> pd.Series:
    if not cols:
        return pd.Series(0.0, index=df.index, dtype=float)
    out = pd.Series(0.0, index=df.index, dtype=float)
    for col in cols:
        out = out + safe_numeric_col(df, col)
    return out


def rename_recipe_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "recipe_id" not in df.columns:
        for cand in ["id", "recipeID", "recipeId"]:
            if cand in df.columns:
                df = df.rename(columns={cand: "recipe_id"})
                break
    if "title" not in df.columns:
        for cand in ["recipe_title", "name"]:
            if cand in df.columns:
                df = df.rename(columns={cand: "title"})
                break
    if "title" not in df.columns:
        df["title"] = ""
    if "recipe_id" not in df.columns:
        raise ValueError("CSV must contain recipe_id (or id/recipeID/recipeId)")
    df["recipe_id"] = df["recipe_id"].astype(str)
    df["title"] = df["title"].fillna("").astype(str)
    return df


def build_material_features_from_filtered_amounts(df_amt: pd.DataFrame) -> pd.DataFrame:
    df_amt = rename_recipe_columns(df_amt)

    out = pd.DataFrame({
        "recipe_id": df_amt["recipe_id"],
        "title": df_amt["title"],
    })

    egg_base = sum_cols(df_amt, EGG_COLS)
    dairy_total = sum_cols(df_amt, DAIRY_COLS)
    soy_total = sum_cols(df_amt, SOY_COLS)
    gelling_total = sum_cols(df_amt, GELLING_AGENT_COLS)
    sweetener_total = sum_cols(df_amt, SWEETENER_COLS)
    sugar_only_total = sum_cols(df_amt, SUGAR_ONLY_COLS)

    protein_base = egg_base + dairy_total + soy_total

    out["egg_base_g"] = egg_base
    out["dairy_total_g"] = dairy_total
    out["soy_total_g"] = soy_total
    out["protein_base"] = protein_base
    out["gelling_agent_total_g"] = gelling_total
    out["sweetener_total_g"] = sweetener_total
    out["砂糖_g"] = sugar_only_total

    out["sugar_present"] = (sweetener_total > 0).astype(int)
    out["protein_present"] = (protein_base > 0).astype(int)
    out["sugar_only_present"] = (sugar_only_total > 0).astype(int)
    return out


def build_process_features(filtered_recipe_ids: pd.DataFrame, recipe_text_df: pd.DataFrame):
    recipe_text_df = rename_recipe_columns(recipe_text_df)

    if "steps_combined" not in recipe_text_df.columns:
        raise ValueError("RECIPE_TEXT_CSV must contain steps_combined")

    text_subset = recipe_text_df[["recipe_id", "title", "steps_combined"]].copy()
    # 対象レシピはフィルタ済みCSVに存在するものだけ
    df_target = filtered_recipe_ids[["recipe_id", "title"]].merge(
        text_subset,
        on="recipe_id",
        how="left",
        suffixes=("_filtered", "_text"),
    )

    # title はフィルタ済みCSV側を優先
    df_target["title"] = df_target["title_filtered"].fillna(df_target.get("title_text", "")).fillna("")
    df_target["steps_combined"] = df_target["steps_combined"].fillna("")

    rows = []
    matched_rows = []

    for _, row in df_target.iterrows():
        rid = str(row["recipe_id"])
        title = row.get("title", "")
        steps = split_steps(row.get("steps_combined", ""))

        flags, matched = detect_process_flags(steps)
        out = {
            "recipe_id": rid,
            "title": title,
            **flags,
            "steps_found": int(bool(steps)),
            "n_steps": len(steps),
        }
        rows.append(out)

        for m in matched:
            matched_rows.append({
                "recipe_id": rid,
                "title": title,
                "process": m["process"],
                "matched_step": m["matched_step"],
            })

    return pd.DataFrame(rows), pd.DataFrame(matched_rows)


def build_integrated_features(df_mat: pd.DataFrame, df_proc: pd.DataFrame) -> pd.DataFrame:
    df = df_mat.merge(df_proc, on=["recipe_id", "title"], how="left")

    for col in [
        "bake_flag", "steam_flag", "cool_flag", "heat_flag", "caramel_process_flag",
        "steps_found", "n_steps"
    ]:
        if col not in df.columns:
            df[col] = 0
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)

    protein_coagulation_state = (
        (df["bake_flag"] > 0)
        | (df["steam_flag"] > 0)
        | (df["cool_flag"] > 0)
        | (df["heat_flag"] > 0)
    ).astype(int)

    df["protein_coagulation_state"] = protein_coagulation_state
    df["protein_release_inhibition_score"] = df["protein_base"] * protein_coagulation_state
    df["gel_release_inhibition_score"] = df["gelling_agent_total_g"]
    df["maillard_flag"] = (
        (df["sugar_present"] == 1)
        & (df["protein_present"] == 1)
        & (df["bake_flag"] == 1)
    ).astype(int)
    df["caramel_flag"] = (
        (df["sugar_only_present"] == 1)
        & (df["caramel_process_flag"] == 1)
    ).astype(int)

    keep_cols = [
        "recipe_id", "title",
        "egg_base_g", "dairy_total_g", "soy_total_g",
        "protein_base", "gelling_agent_total_g", "sweetener_total_g", "砂糖_g",
        "sugar_present", "protein_present", "sugar_only_present",
        "bake_flag", "steam_flag", "cool_flag", "heat_flag", "caramel_process_flag",
        "steps_found", "n_steps", "protein_coagulation_state",
        "protein_release_inhibition_score",
        "gel_release_inhibition_score",
        "maillard_flag", "caramel_flag",
    ]
    return df[keep_cols].copy()


def save_df(df: pd.DataFrame, filename: str):
    df.to_csv(os.path.join(OUTPUT_DIR, filename), index=False, encoding=ENCODING)


def main():
    if not os.path.exists(FILTERED_RECIPE_AMOUNT_CSV):
        raise FileNotFoundError(FILTERED_RECIPE_AMOUNT_CSV)
    if not os.path.exists(RECIPE_TEXT_CSV):
        raise FileNotFoundError(RECIPE_TEXT_CSV)

    df_amt = pd.read_csv(FILTERED_RECIPE_AMOUNT_CSV, encoding=ENCODING)
    df_text = pd.read_csv(RECIPE_TEXT_CSV, encoding=ENCODING)

    df_amt = rename_recipe_columns(df_amt)
    df_mat = build_material_features_from_filtered_amounts(df_amt)
    df_proc, matched = build_process_features(df_amt[["recipe_id", "title"]].copy(), df_text)
    df_final = build_integrated_features(df_mat, df_proc)

    dict_rows = []
    for proc, kws in PROCESS_KEYWORDS.items():
        for kw in kws:
            dict_rows.append({"process": proc, "keyword": kw})
    dict_df = pd.DataFrame(dict_rows)

    save_df(df_mat, "reaction_material_features_filtered.csv")
    save_df(df_proc, "reaction_process_flags_filtered.csv")
    save_df(matched, "reaction_matched_steps_long_filtered.csv")
    save_df(df_final, "reaction_features_filtered.csv")
    save_df(dict_df, "reaction_process_dictionary.csv")

    print("Done.")
    print(f"n_target_recipes={len(df_amt):,}")
    print(os.path.join(OUTPUT_DIR, "reaction_features_filtered.csv"))


if __name__ == "__main__":
    main()
