
import os
import re
import argparse
import unicodedata
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


ENCODING = "utf-8-sig"

# ------------------------------------------------------------
# Perception lexicon
# strong terms decide labels; support terms are weaker clues.
# neutral terms are intentionally not used for direct labeling.
# ------------------------------------------------------------
PERCEPTION_DICT: Dict[str, Dict[str, float]] = {
    "egg_rich_strong": {
        "濃厚": 1.0,
        "コク": 1.0,
        "コクがある": 1.0,
        "卵感": 2.0,
        "たまご感": 2.0,
        "卵の味": 2.0,
        "たまごの味": 2.0,
        "卵が濃い": 2.0,
        "たまごが濃い": 2.0,
        "卵黄": 2.0,
        "黄身": 1.5,
        "カスタード": 2.0,
        "カスタード感": 2.0,
        "カスタードプリン": 2.0,
        "卵たっぷり": 2.0,
        "たまごたっぷり": 2.0,
        "リッチ": 1.0,
        "贅沢な味": 1.0,
        "深い味": 1.0,
        "まったり": 1.0,
    },
    "egg_rich_support": {
        "焼きプリン": 1.0,
        "蒸しプリン": 1.0,
        "昔ながら": 1.0,
        "固め": 1.0,
        "硬め": 1.0,
        "しっかり": 0.8,
        "もっちり": 0.8,
        "ずっしり": 0.8,
        "ねっとり": 1.0,
        "もったり": 1.0,
    },
    "milky_strong": {
        "ミルク": 1.5,
        "ミルキー": 1.5,
        "牛乳感": 2.0,
        "牛乳の味": 2.0,
        "ミルク感": 2.0,
        "クリーミー": 1.5,
        "クリームっぽい": 1.5,
        "ミルクっぽい": 1.5,
        "まろやか": 1.0,
        "やさしい味": 1.0,
        "優しい味": 1.0,
        "あっさり": 1.0,
        "さっぱり": 1.0,
        "ミルクプリン": 2.0,
        "牛乳プリン": 2.0,
        "ババロア": 1.5,
        "ババロアみたい": 2.0,
        "パンナコッタ": 1.5,
        "パンナコッタみたい": 2.0,
    },
    "milky_support": {
        "なめらか": 0.7,
        "ふるふる": 0.8,
        "ふわとろ": 0.8,
        "とろける": 0.6,
        "やわらか": 0.5,
        "柔らか": 0.5,
        "ぷるぷる": 0.5,
    },
    "neutral_texture": {
        "とろ": 0.0,
        "とろとろ": 0.0,
    },
}


def normalize_text(s) -> str:
    if s is None or (isinstance(s, float) and pd.isna(s)):
        return ""
    s = str(s)
    s = unicodedata.normalize("NFKC", s)
    s = s.replace("\xa0", " ")
    s = re.sub(r"[\r\n\t]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def normalize_tsukurepo_text(s: str) -> str:
    s = normalize_text(s).lower()
    s = s.replace("〜", "ー").replace("～", "ー")
    s = s.replace("タマゴ", "たまご").replace("玉子", "たまご").replace("卵", "たまご")
    s = s.replace("ミルク感たっぷり", "ミルク感")
    return s


def compile_keyword_patterns(perception_dict: Dict[str, Dict[str, float]]) -> Dict[str, List[Tuple[str, float, re.Pattern]]]:
    compiled = {}
    for cat, words in perception_dict.items():
        pats = []
        for word, weight in words.items():
            w = normalize_tsukurepo_text(word)
            pats.append((word, float(weight), re.compile(re.escape(w))))
        compiled[cat] = pats
    return compiled


COMPILED_PATTERNS = compile_keyword_patterns(PERCEPTION_DICT)


def ensure_exists(path: str, label: str) -> str:
    if not os.path.exists(path):
        raise FileNotFoundError(f"{label} not found: {path}")
    return path


def save_df(df: pd.DataFrame, outdir: str, filename: str):
    df.to_csv(os.path.join(outdir, filename), index=False, encoding=ENCODING)


def load_recipe_wide(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path, encoding=ENCODING)
    if "recipe_id" not in df.columns:
        raise ValueError(f"{os.path.basename(csv_path)} must contain recipe_id")
    if "title" not in df.columns:
        df["title"] = ""
    df["recipe_id"] = df["recipe_id"].astype(str)
    df["title"] = df["title"].fillna("").astype(str)
    fixed_cols = {"recipe_id", "title"}
    ingredient_cols = [c for c in df.columns if c not in fixed_cols]
    for c in ingredient_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)
    return df


def load_recipes_with_tsukurepo(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path, encoding=ENCODING)
    required = {"recipe_id", "title", "tsukurepo_combined"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{os.path.basename(csv_path)} missing columns: {missing}")
    df["recipe_id"] = df["recipe_id"].astype(str)
    #df["title"] = df["title"].fillna("").astype(str)
    df["title"] = df["title"].fillna("").map(normalize_text)
    #df["tsukurepo_combined"] = df["tsukurepo_combined"].fillna("").astype(str)
    df["tsukurepo_combined"] = df["tsukurepo_combined"].fillna("").map(normalize_text)
    return df[["recipe_id", "title", "tsukurepo_combined"]].copy()


def load_numeric_compounds(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path, encoding=ENCODING)
    required = {"canonical", "compound_name", "mg_per_g"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{os.path.basename(csv_path)} missing columns: {missing}")
    df["canonical"] = df["canonical"].map(normalize_text)
    df["compound_name"] = df["compound_name"].map(normalize_text)
    df["mg_per_g"] = pd.to_numeric(df["mg_per_g"], errors="coerce")
    df = df[(df["canonical"] != "") & (df["compound_name"] != "")].copy()
    df = df[df["mg_per_g"].notna() & (df["mg_per_g"] > 0)].copy()
    df = df.groupby(["canonical", "compound_name"], as_index=False)["mg_per_g"].max()
    return df


def load_oav_master(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path, encoding=ENCODING)
    required = {"compound_name", "unique_threshold_ug_per_L"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{os.path.basename(csv_path)} missing columns: {missing}")
    df["compound_name"] = df["compound_name"].map(normalize_text)
    df["unique_threshold_ug_per_L"] = pd.to_numeric(df["unique_threshold_ug_per_L"], errors="coerce")
    if "threshold_master_found" in df.columns:
        df["threshold_master_found"] = pd.to_numeric(df["threshold_master_found"], errors="coerce").fillna(0).astype(int)
        df = df[df["threshold_master_found"] == 1].copy()
    df = df[(df["compound_name"] != "") & df["unique_threshold_ug_per_L"].notna() & (df["unique_threshold_ug_per_L"] > 0)].copy()
    df = df.drop_duplicates(subset=["compound_name"], keep="first")
    return df


def recipe_wide_to_long(df_wide: pd.DataFrame, value_name: str) -> pd.DataFrame:
    ingredient_cols = [c for c in df_wide.columns if c not in {"recipe_id", "title"}]
    df_long = df_wide.melt(
        id_vars=["recipe_id", "title"],
        value_vars=ingredient_cols,
        var_name="canonical",
        value_name=value_name,
    )
    df_long["canonical"] = df_long["canonical"].map(normalize_text)
    df_long[value_name] = pd.to_numeric(df_long[value_name], errors="coerce").fillna(0.0)
    df_long = df_long[df_long[value_name] > 0].copy()
    return df_long


def build_mr_best_effort_table(df_grams_wide: pd.DataFrame) -> pd.DataFrame:
    out = df_grams_wide[["recipe_id", "title"]].copy()
    ingredient_cols = [c for c in df_grams_wide.columns if c not in {"recipe_id", "title"}]
    out["M_r_best_effort_whitelist_g"] = df_grams_wide[ingredient_cols].sum(axis=1) if ingredient_cols else 0.0
    out["M_r_best_effort_whitelist_L_approx"] = out["M_r_best_effort_whitelist_g"] / 1000.0
    return out


def count_category_hits(text: str) -> Tuple[Dict[str, float], Dict[str, List[str]]]:
    norm = normalize_tsukurepo_text(text)
    scores: Dict[str, float] = {}
    matched_words: Dict[str, List[str]] = {}
    for cat, pats in COMPILED_PATTERNS.items():
        score = 0.0
        hit_words: List[str] = []
        for original_word, weight, pattern in pats:
            n_hits = len(pattern.findall(norm))
            if n_hits > 0:
                score += weight * n_hits
                hit_words.extend([original_word] * n_hits)
        scores[cat] = score
        matched_words[cat] = hit_words
    return scores, matched_words


def assign_composition_label(egg_score: float, milky_score: float, hard_margin: float, min_total_score: float) -> Tuple[str, float]:
    total_score = egg_score + milky_score
    score = egg_score - milky_score
    if total_score < min_total_score:
        return "no_evidence", score
    if score >= hard_margin:
        return "egg_rich", score
    if score <= -hard_margin:
        return "milky", score
    return "ambiguous", score


def build_composition_label_table(filtered_bow: pd.DataFrame, recipes_tsukurepo: pd.DataFrame, hard_margin: float, min_total_score: float) -> pd.DataFrame:
    base = filtered_bow[["recipe_id", "title"]].copy()
    merged = base.merge(
        recipes_tsukurepo[["recipe_id", "tsukurepo_combined"]],
        on="recipe_id",
        how="left",
    )
    merged["tsukurepo_combined"] = merged["tsukurepo_combined"].fillna("")

    rows = []
    for _, row in merged.iterrows():
        scores, matched_words = count_category_hits(row["tsukurepo_combined"])
        egg_score = scores.get("egg_rich_strong", 0.0) + scores.get("egg_rich_support", 0.0)
        milky_score = scores.get("milky_strong", 0.0) + scores.get("milky_support", 0.0)
        composition_label, composition_score = assign_composition_label(egg_score, milky_score, hard_margin, min_total_score)

        binary = np.nan
        if composition_label == "egg_rich":
            binary = 1
        elif composition_label == "milky":
            binary = 0

        rows.append({
            "recipe_id": row["recipe_id"],
            "title": row["title"],
            "tsukurepo_combined": row["tsukurepo_combined"],
            "egg_rich_score": egg_score,
            "milky_score": milky_score,
            "egg_rich_strong_words": " | ".join(matched_words.get("egg_rich_strong", [])),
            "egg_rich_support_words": " | ".join(matched_words.get("egg_rich_support", [])),
            "milky_strong_words": " | ".join(matched_words.get("milky_strong", [])),
            "milky_support_words": " | ".join(matched_words.get("milky_support", [])),
            "neutral_texture_words": " | ".join(matched_words.get("neutral_texture", [])),
            "composition_score": composition_score,
            "composition_label": composition_label,
            "composition_binary_label": binary,
        })

    out = pd.DataFrame(rows)
    out["composition_binary_label"] = pd.to_numeric(out["composition_binary_label"], errors="coerce")
    return out


def build_recipe_features(recipe_grams_long: pd.DataFrame, mr_df: pd.DataFrame, compound_df: pd.DataFrame, oav_master: pd.DataFrame):
    merged = recipe_grams_long.merge(compound_df, on="canonical", how="left")
    merged = merged[merged["compound_name"].notna()].copy()

    merged = merged.merge(
        mr_df[["recipe_id", "M_r_best_effort_whitelist_g", "M_r_best_effort_whitelist_L_approx"]],
        on="recipe_id",
        how="left",
    )

    merged["compound_mg_from_ingredient"] = merged["grams"] * merged["mg_per_g"]
    merged["compound_ug_from_ingredient"] = merged["compound_mg_from_ingredient"] * 1000.0

    recipe_compound = (
        merged.groupby(["recipe_id", "title", "compound_name"], as_index=False)
        .agg(
            total_compound_ug=("compound_ug_from_ingredient", "sum"),
            M_r_best_effort_whitelist_g=("M_r_best_effort_whitelist_g", "first"),
            M_r_best_effort_whitelist_L_approx=("M_r_best_effort_whitelist_L_approx", "first"),
        )
    )

    recipe_compound["C_prime_ug_per_L_approx"] = np.where(
        recipe_compound["M_r_best_effort_whitelist_L_approx"] > 0,
        recipe_compound["total_compound_ug"] / recipe_compound["M_r_best_effort_whitelist_L_approx"],
        np.nan,
    )

    recipe_compound = recipe_compound.merge(
        oav_master[["compound_name", "unique_threshold_ug_per_L"]],
        on="compound_name",
        how="left",
    )

    recipe_compound["threshold_found"] = recipe_compound["unique_threshold_ug_per_L"].notna().astype(int)

    recipe_compound["oav"] = np.where(
        (recipe_compound["threshold_found"] == 1) &
        (recipe_compound["unique_threshold_ug_per_L"] > 0) &
        recipe_compound["C_prime_ug_per_L_approx"].notna(),
        recipe_compound["C_prime_ug_per_L_approx"] / recipe_compound["unique_threshold_ug_per_L"],
        np.nan,
    )

    recipe_compound["log1p_oav"] = np.log1p(recipe_compound["oav"].clip(lower=0))

    recipe_cprime_wide = (
        recipe_compound.pivot_table(
            index=["recipe_id", "title"],
            columns="compound_name",
            values="C_prime_ug_per_L_approx",
            aggfunc="sum",
            fill_value=0.0,
        )
        .reset_index()
    )

    recipe_oav_wide = (
        recipe_compound.pivot_table(
            index=["recipe_id", "title"],
            columns="compound_name",
            values="oav",
            aggfunc="sum",
            fill_value=0.0,
        )
        .reset_index()
    )

    recipe_log_oav_wide = (
        recipe_compound.pivot_table(
            index=["recipe_id", "title"],
            columns="compound_name",
            values="log1p_oav",
            aggfunc="sum",
            fill_value=0.0,
        )
        .reset_index()
    )

    return recipe_compound, recipe_cprime_wide, recipe_oav_wide, recipe_log_oav_wide


def merge_labels(feature_df: pd.DataFrame, label_df: pd.DataFrame) -> pd.DataFrame:
    meta_cols = [
        "recipe_id", "tsukurepo_combined", "egg_rich_score", "milky_score",
        "egg_rich_strong_words", "egg_rich_support_words",
        "milky_strong_words", "milky_support_words", "neutral_texture_words",
        "composition_score", "composition_label", "composition_binary_label",
    ]
    out = feature_df.merge(label_df[meta_cols], on="recipe_id", how="left")
    front_cols = [
        "recipe_id", "title", "composition_label", "composition_binary_label",
        "composition_score", "egg_rich_score", "milky_score",
        "egg_rich_strong_words", "egg_rich_support_words",
        "milky_strong_words", "milky_support_words", "neutral_texture_words",
        "tsukurepo_combined",
    ]
    remaining = [c for c in out.columns if c not in front_cols]
    return out[front_cols + remaining]


def compute_feature_correlations(df: pd.DataFrame, label_col: str, meta_cols: List[str]) -> pd.DataFrame:
    tmp = df.copy()
    tmp = tmp[tmp[label_col].notna()].copy()
    tmp[label_col] = pd.to_numeric(tmp[label_col], errors="coerce")
    feature_cols = [c for c in tmp.columns if c not in meta_cols]
    rows = []
    y = tmp[label_col].astype(float)
    for col in feature_cols:
        x = pd.to_numeric(tmp[col], errors="coerce").fillna(0.0)
        std = float(x.std(ddof=0))
        if std == 0 or y.std(ddof=0) == 0:
            corr = np.nan
        else:
            corr = float(np.corrcoef(x, y)[0, 1])
        rows.append({
            "feature": col,
            "pearson_r_with_label": corr,
            "abs_r": abs(corr) if pd.notna(corr) else np.nan,
            "mean_in_egg_label1": float(x[y == 1].mean()) if (y == 1).any() else np.nan,
            "mean_in_milky_label0": float(x[y == 0].mean()) if (y == 0).any() else np.nan,
            "nonzero_recipes": int((x > 0).sum()),
            "feature_std": std,
        })
    out = pd.DataFrame(rows).sort_values(["abs_r", "feature"], ascending=[False, True]).reset_index(drop=True)
    return out


def select_top_n_features(corr_df: pd.DataFrame, n: int) -> List[str]:
    valid = corr_df[corr_df["abs_r"].notna()].copy()
    return valid.head(n)["feature"].tolist()


def make_topn_dataset(df: pd.DataFrame, selected_features: List[str], front_cols: List[str]) -> pd.DataFrame:
    keep = [c for c in front_cols if c in df.columns] + [c for c in selected_features if c in df.columns]
    return df[keep].copy()


def make_nonzero_only_dataset(df: pd.DataFrame, front_cols: List[str]) -> pd.DataFrame:
    feature_cols = [c for c in df.columns if c not in front_cols]
    keep_features = []
    for col in feature_cols:
        x = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
        if (x != 0).any():
            keep_features.append(col)
    keep = [c for c in front_cols if c in df.columns] + keep_features
    return df[keep].copy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recipes_csv", default="../data_from_mongo_ner/recipes_one_row_per_recipe.csv")
    ap.add_argument("--grams_csv", default="../compound_scraping/recipe_oav_feature_tables/pudding_amounts_bow_whitelist_only_white_ratio_ge_08_best_effort.csv")
    ap.add_argument("--numeric_compounds_csv", default="../compound_scraping/vcf_ingred_compound_tables/vcf_ingredient_compounds_numeric_only.csv")
    ap.add_argument("--oav_master_csv", default="../compound_flavor_profile/target_oav_threshold_master_imputed.csv")
    ap.add_argument("--output_dir", default="correlation_tables")
    ap.add_argument("--hard_margin", type=float, default=1.0)
    ap.add_argument("--min_total_score", type=float, default=1.0)
    ap.add_argument("--topn_list", default="10,20,200,500")
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    recipes_csv = ensure_exists(args.recipes_csv, "Recipes CSV")
    grams_csv = ensure_exists(args.grams_csv, "Whitelist-only grams CSV")
    numeric_csv = ensure_exists(args.numeric_compounds_csv, "Numeric compounds CSV")
    oav_csv = ensure_exists(args.oav_master_csv, "OAV master CSV")

    recipes_df = load_recipes_with_tsukurepo(recipes_csv)
    df_grams = load_recipe_wide(grams_csv)
    compound_df = load_numeric_compounds(numeric_csv)
    oav_master = load_oav_master(oav_csv)

    label_df_all = build_composition_label_table(df_grams, recipes_df, args.hard_margin, args.min_total_score)
    label_df_labeled = label_df_all[label_df_all["composition_label"].isin(["egg_rich", "milky"])].copy()
    keep_ids = set(label_df_labeled["recipe_id"].astype(str))

    df_grams_labeled = df_grams[df_grams["recipe_id"].astype(str).isin(keep_ids)].copy()
    grams_long = recipe_wide_to_long(df_grams_labeled, "grams")
    mr_df = build_mr_best_effort_table(df_grams_labeled)

    recipe_compound_long, recipe_cprime_wide, recipe_oav_wide, recipe_log_oav_wide = build_recipe_features(
        grams_long, mr_df, compound_df, oav_master
    )

    recipe_grams_wide_labeled = merge_labels(df_grams_labeled, label_df_labeled)
    recipe_cprime_wide_labeled = merge_labels(recipe_cprime_wide, label_df_labeled)
    recipe_oav_wide_labeled = merge_labels(recipe_oav_wide, label_df_labeled)
    recipe_log_oav_wide_labeled = merge_labels(recipe_log_oav_wide, label_df_labeled)

    label_counts = (
        label_df_labeled["composition_label"]
        .value_counts(dropna=False)
        .rename_axis("composition_label")
        .reset_index(name="n_recipes")
    )

    meta_cols = [
        "recipe_id", "title", "composition_label", "composition_binary_label",
        "composition_score", "egg_rich_score", "milky_score",
        "egg_rich_strong_words", "egg_rich_support_words",
        "milky_strong_words", "milky_support_words", "neutral_texture_words",
        "tsukurepo_combined",
    ]

    save_df(label_df_all, args.output_dir, "recipe_tsukurepo_composition_labels_all.csv")
    save_df(label_df_labeled, args.output_dir, "recipe_tsukurepo_composition_labels_binary_only.csv")
    save_df(label_counts, args.output_dir, "recipe_tsukurepo_composition_label_counts_binary_only.csv")
    save_df(recipe_grams_wide_labeled, args.output_dir, "recipe_grams_whitelist_composition_labeled_wide.csv")
    save_df(recipe_cprime_wide_labeled, args.output_dir, "recipe_Cprime_whitelist_composition_labeled_wide.csv")
    save_df(recipe_oav_wide_labeled, args.output_dir, "recipe_oav_whitelist_composition_labeled_wide.csv")
    save_df(recipe_log_oav_wide_labeled, args.output_dir, "recipe_log1p_oav_whitelist_composition_labeled_wide.csv")

    save_df(make_nonzero_only_dataset(recipe_grams_wide_labeled, meta_cols), args.output_dir, "recipe_grams_whitelist_composition_labeled_wide_nonzero_only.csv")
    save_df(make_nonzero_only_dataset(recipe_cprime_wide_labeled, meta_cols), args.output_dir, "recipe_Cprime_whitelist_composition_labeled_wide_nonzero_only.csv")
    save_df(make_nonzero_only_dataset(recipe_oav_wide_labeled, meta_cols), args.output_dir, "recipe_oav_whitelist_composition_labeled_wide_nonzero_only.csv")
    save_df(make_nonzero_only_dataset(recipe_log_oav_wide_labeled, meta_cols), args.output_dir, "recipe_log1p_oav_whitelist_composition_labeled_wide_nonzero_only.csv")

    

    grams_corr = compute_feature_correlations(recipe_grams_wide_labeled, "composition_binary_label", meta_cols)
    oav_corr = compute_feature_correlations(recipe_oav_wide_labeled, "composition_binary_label", meta_cols)
    logoav_corr = compute_feature_correlations(recipe_log_oav_wide_labeled, "composition_binary_label", meta_cols)
    cprime_corr = compute_feature_correlations(recipe_cprime_wide_labeled, "composition_binary_label", meta_cols)

    save_df(grams_corr, args.output_dir, "corr_grams_vs_label.csv")
    save_df(oav_corr, args.output_dir, "corr_oav_vs_label.csv")
    save_df(logoav_corr, args.output_dir, "corr_log1p_oav_vs_label.csv")
    save_df(cprime_corr, args.output_dir, "corr_cprime_vs_label.csv")

    topn_list = [int(x.strip()) for x in str(args.topn_list).split(",") if x.strip()]
    for n in topn_list:
        grams_top = select_top_n_features(grams_corr, n)
        oav_top = select_top_n_features(oav_corr, n)
        logoav_top = select_top_n_features(logoav_corr, n)
        cprime_top = select_top_n_features(cprime_corr, n)

        save_df(make_topn_dataset(recipe_grams_wide_labeled, grams_top, meta_cols), args.output_dir, f"recipe_grams_top{n}_by_abs_corr.csv")
        save_df(make_topn_dataset(recipe_oav_wide_labeled, oav_top, meta_cols), args.output_dir, f"recipe_oav_top{n}_by_abs_corr.csv")
        save_df(make_topn_dataset(recipe_log_oav_wide_labeled, logoav_top, meta_cols), args.output_dir, f"recipe_log1p_oav_top{n}_by_abs_corr.csv")
        save_df(make_topn_dataset(recipe_cprime_wide_labeled, cprime_top, meta_cols), args.output_dir, f"recipe_cprime_top{n}_by_abs_corr.csv")

    print("Done.")
    print("Labeled recipes:", len(label_df_labeled))
    print(label_counts)


if __name__ == "__main__":
    main()
