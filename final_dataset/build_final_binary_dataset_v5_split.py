import os
from typing import List, Tuple

import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = BASE_DIR
ENCODING = "utf-8-sig"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ===== 入力候補 =====
OAV_FEATURES_CSV_CANDIDATES = [
    os.path.join(
        BASE_DIR,
        "..",
        "compound_scraping",
        "recipe_oav_feature_tables",
        "recipe_oav_whitelist_best_effort_wide_from_grams_nonzero_only.csv",
    ),
    os.path.join(BASE_DIR, "recipe_oav_whitelist_best_effort_wide_from_grams_nonzero_only.csv"),
]

LOGOAV_FEATURES_CSV_CANDIDATES = [
    os.path.join(
        BASE_DIR,
        "..",
        "compound_scraping",
        "recipe_oav_feature_tables",
        "recipe_log1p_oav_whitelist_best_effort_wide_from_grams_nonzero_only.csv",
    ),
    # os.path.join(BASE_DIR, "recipe_log1p_oav_whitelist_best_effort_wide_from_grams_nonzero_only.csv"),
]

REACTION_FEATURES_CSV_CANDIDATES = [
    os.path.join(BASE_DIR, "..", "recipe_step_feature", "reaction_features_filtered.csv"),
    # os.path.join(BASE_DIR, "reaction_features_filtered.csv"),
]

PUDDING_CORE_CSV_CANDIDATES = [
    os.path.join(BASE_DIR, "..", "recipe_filter", "pudding_core_recipes.csv"),
    # os.path.join(BASE_DIR, "pudding_core_recipes.csv"),
]

HIGH_THRESHOLD =10
LOW_MIN = 1
LOW_MAX = 1

REACTION_COLS = [
    "protein_release_inhibition_score",
    "gel_release_inhibition_score",
    "maillard_flag",
    "caramel_flag",
    "bake_flag",
    "steam_flag",
]

TOP_K_OAV_FEATURES = 500

LABEL_COLS_BASE = [
    "recipe_id",
    "title",
    "tsukurepo_count",
    "label_high",
    "label_low",
    "is_binary_target",
    "y_binary",
]


def resolve_existing_path(candidates: List[str], name: str) -> str:
    for path in candidates:
        if os.path.exists(path):
            return path
    joined = "\n".join(candidates)
    raise FileNotFoundError(f"{name} not found. Tried:\n{joined}")



def load_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(path, encoding=ENCODING)



def ensure_recipe_id(df: pd.DataFrame, source_name: str) -> pd.DataFrame:
    if "recipe_id" not in df.columns:
        for cand in ["id", "recipeID", "recipeId"]:
            if cand in df.columns:
                df = df.rename(columns={cand: "recipe_id"})
                break
    if "recipe_id" not in df.columns:
        raise ValueError(f"{source_name} must contain recipe_id")
    df = df.copy()
    df["recipe_id"] = df["recipe_id"].astype(str)
    return df



def pick_existing_cols(df: pd.DataFrame, cols: List[str]) -> List[str]:
    return [c for c in cols if c in df.columns]



def rename_feature_block_columns(df: pd.DataFrame, prefix: str) -> pd.DataFrame:
    df = df.copy()
    protected = {"recipe_id", "title"}
    rename_map = {c: f"{prefix}{c}" for c in df.columns if c not in protected}
    return df.rename(columns=rename_map)



def merge_title_safely(df: pd.DataFrame, incoming_title_col: str) -> pd.DataFrame:
    if incoming_title_col not in df.columns:
        return df

    if "title" not in df.columns:
        return df.rename(columns={incoming_title_col: "title"})

    base_title = df["title"].fillna("").astype(str).str.strip()
    incoming_title = df[incoming_title_col].fillna("").astype(str).str.strip()
    df = df.copy()
    df["title"] = np.where(base_title.eq(""), incoming_title, df["title"])
    return df.drop(columns=[incoming_title_col])



def build_binary_label(df_core: pd.DataFrame, high_threshold: int, low_min: int, low_max: int) -> pd.DataFrame:
    df_core = ensure_recipe_id(df_core, "pudding_core_recipes.csv")
    if "tsukurepo_count" not in df_core.columns:
        raise ValueError("pudding_core_recipes.csv must contain tsukurepo_count")

    out = df_core.copy()
    out["tsukurepo_count"] = pd.to_numeric(out["tsukurepo_count"], errors="coerce")
    out["label_high"] = (out["tsukurepo_count"] >= high_threshold).astype(int)
    out["label_low"] = (
        (out["tsukurepo_count"] >= low_min)
        & (out["tsukurepo_count"] <= low_max)
    ).astype(int)
    out["is_binary_target"] = ((out["label_high"] == 1) | (out["label_low"] == 1)).astype(int)
    out["y_binary"] = np.where(
        out["label_high"] == 1,
        1,
        np.where(out["label_low"] == 1, 0, np.nan),
    )

    keep_cols = [c for c in LABEL_COLS_BASE if c in out.columns]
    return out[keep_cols].copy()



def infer_minimal_feature_groups(
    df: pd.DataFrame,
    reaction_cols_prefixed: List[str],
    log_oav_cols_prefixed: List[str],
) -> Tuple[List[str], List[str], List[str]]:
    label_cols = [c for c in LABEL_COLS_BASE if c in df.columns]
    category_cols = [c for c in df.columns if ("oav_cat_" in c or "log_oav_cat_" in c)]

    excluded = set(label_cols + category_cols + reaction_cols_prefixed + log_oav_cols_prefixed)
    oav_candidate_cols = [
        c
        for c in df.columns
        if c not in excluded
        and pd.api.types.is_numeric_dtype(df[c])
        and not c.startswith("log_oav__")
        and not c.startswith("reaction__")
    ]
    return label_cols, category_cols, oav_candidate_cols



def select_top_oav_features(df: pd.DataFrame, oav_candidate_cols: List[str], top_k: int) -> List[str]:
    if not oav_candidate_cols:
        return []
    sums = (
        df[oav_candidate_cols]
        .apply(pd.to_numeric, errors="coerce")
        .fillna(0.0)
        .sum(axis=0)
        .sort_values(ascending=False)
    )
    return sums.head(top_k).index.tolist()



def fill_numeric_except_labels(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    non_fill_cols = set(LABEL_COLS_BASE)
    for c in df.columns:
        if c not in non_fill_cols and pd.api.types.is_numeric_dtype(df[c]):
            df[c] = df[c].fillna(0.0)
    return df



def get_label_cols(df: pd.DataFrame) -> List[str]:
    return [c for c in LABEL_COLS_BASE if c in df.columns]



def build_final_dataset() -> None:
    oav_path = resolve_existing_path(OAV_FEATURES_CSV_CANDIDATES, "OAV_FEATURES_CSV")
    logoav_path = resolve_existing_path(LOGOAV_FEATURES_CSV_CANDIDATES, "LOGOAV_FEATURES_CSV")
    reaction_path = resolve_existing_path(REACTION_FEATURES_CSV_CANDIDATES, "REACTION_FEATURES_CSV")
    core_path = resolve_existing_path(PUDDING_CORE_CSV_CANDIDATES, "PUDDING_CORE_CSV")

    df_oav = ensure_recipe_id(load_csv(oav_path), "OAV features")
    df_logoav = ensure_recipe_id(load_csv(logoav_path), "logOAV features")
    df_react = ensure_recipe_id(load_csv(reaction_path), "reaction features")
    df_core = load_csv(core_path)

    if "title" not in df_oav.columns:
        df_oav["title"] = ""
    if "title" not in df_logoav.columns:
        df_logoav["title"] = ""
    if "title" not in df_react.columns:
        df_react["title"] = ""

    df_logoav = rename_feature_block_columns(df_logoav, "log_oav__")

    react_cols = pick_existing_cols(df_react, REACTION_COLS)
    react_keep = ["recipe_id", "title"] + react_cols
    react_keep = [c for c in react_keep if c in df_react.columns]
    df_react_small = df_react[react_keep].copy()
    df_react_small = rename_feature_block_columns(df_react_small, "reaction__")
    reaction_cols_prefixed = [f"reaction__{c}" for c in react_cols if f"reaction__{c}" in df_react_small.columns]

    label_df = build_binary_label(df_core, HIGH_THRESHOLD, LOW_MIN, LOW_MAX)

    merged = df_oav.merge(df_logoav, on="recipe_id", how="inner", suffixes=("", "_logoav"))
    merged = merge_title_safely(merged, "title_logoav")
    merged = merge_title_safely(merged, "log_oav__title")

    merged = merged.merge(df_react_small, on="recipe_id", how="left", suffixes=("", "_reaction"))
    merged = merge_title_safely(merged, "title_reaction")

    merged = merged.merge(label_df, on="recipe_id", how="left", suffixes=("", "_label"))
    merged = merge_title_safely(merged, "title_label")

    train_df = merged[merged["is_binary_target"] == 1].copy()
    train_df = fill_numeric_except_labels(train_df)

    # 出力ファイル間で共通に使う教師ラベル列の固定順
    label_cols_fixed = [c for c in LABEL_COLS_BASE if c in train_df.columns]

    log_oav_cols_prefixed = [
        c for c in train_df.columns if c.startswith("log_oav__") and c != "log_oav__title"
    ]
    _, category_cols, oav_candidate_cols = infer_minimal_feature_groups(
        train_df,
        reaction_cols_prefixed=reaction_cols_prefixed,
        log_oav_cols_prefixed=log_oav_cols_prefixed,
    )
    top_oav_cols = select_top_oav_features(train_df, oav_candidate_cols, TOP_K_OAV_FEATURES)

    # minimal 版: 先頭ラベル列をフルOAV版と共通化
    minimal_feature_cols = label_cols_fixed + top_oav_cols + category_cols + reaction_cols_prefixed
    minimal_feature_cols = [c for c in minimal_feature_cols if c in train_df.columns]
    minimal_feature_cols = list(dict.fromkeys(minimal_feature_cols))
    minimal_df = train_df[minimal_feature_cols].copy()

    # OAVベース: 教師ラベル列を先頭に固定し、logOAV列を除外
    oav_feature_cols = [
        c for c in train_df.columns if (c not in label_cols_fixed and not c.startswith("log_oav__"))
    ]
    oav_only_cols = label_cols_fixed + oav_feature_cols
    oav_only_cols = [c for c in oav_only_cols if c in train_df.columns]
    oav_only_cols = list(dict.fromkeys(oav_only_cols))
    oav_only_df = train_df[oav_only_cols].copy()

    # logOAVベース: 教師ラベル列を先頭に固定し、生OAV列を除外
    keep_for_logoav = set(label_cols_fixed + reaction_cols_prefixed + log_oav_cols_prefixed)
    keep_for_logoav.update([c for c in category_cols if c.startswith("log_oav_cat_")])
    if not any(col.startswith("log_oav_cat_") for col in category_cols):
        keep_for_logoav.update(category_cols)
    logoav_feature_cols = [c for c in train_df.columns if c in keep_for_logoav and c not in label_cols_fixed]
    logoav_only_cols = label_cols_fixed + logoav_feature_cols
    logoav_only_cols = [c for c in logoav_only_cols if c in train_df.columns]
    logoav_only_cols = list(dict.fromkeys(logoav_only_cols))
    logoav_only_df = train_df[logoav_only_cols].copy()

    summary = pd.DataFrame([
        {
            "high_threshold": HIGH_THRESHOLD,
            "low_min": LOW_MIN,
            "low_max": LOW_MAX,
            "n_total_recipes_in_oav": len(df_oav),
            "n_total_recipes_in_logoav": len(df_logoav),
            "n_total_recipes_in_reaction": len(df_react),
            "n_total_recipes_in_core": len(label_df),
            "n_merged_rows_before_binary_filter": len(merged),
            "n_high": int((label_df["label_high"] == 1).sum()),
            "n_low": int((label_df["label_low"] == 1).sum()),
            "n_binary_target": int((label_df["is_binary_target"] == 1).sum()),
            "n_train_rows_after_filter": len(train_df),
            "n_top_oav_features": len(top_oav_cols),
            "n_log_oav_features": len(log_oav_cols_prefixed),
            "n_reaction_features": len(reaction_cols_prefixed),
            "n_minimal_total_columns": len(minimal_feature_cols),
            "n_oav_only_columns": len(oav_only_df.columns),
            "n_logoav_only_columns": len(logoav_only_df.columns),
            "oav_features_csv": oav_path,
            "logoav_features_csv": logoav_path,
            "reaction_features_csv": reaction_path,
            "pudding_core_csv": core_path,
        }
    ])

    pd.DataFrame({"reaction_feature_used": reaction_cols_prefixed}).to_csv(
        os.path.join(OUTPUT_DIR, "reaction_features_used_filtered.csv"), index=False, encoding=ENCODING
    )
    pd.DataFrame({"top_oav_feature": top_oav_cols}).to_csv(
        os.path.join(OUTPUT_DIR, "top_oav_feature_columns_filtered.csv"), index=False, encoding=ENCODING
    )
    pd.DataFrame({"log_oav_feature": log_oav_cols_prefixed}).to_csv(
        os.path.join(OUTPUT_DIR, "log_oav_feature_columns_filtered.csv"), index=False, encoding=ENCODING
    )
    pd.DataFrame({"minimal_feature_column": minimal_feature_cols}).to_csv(
        os.path.join(OUTPUT_DIR, "minimal_feature_columns_filtered.csv"), index=False, encoding=ENCODING
    )

    label_df.to_csv(os.path.join(OUTPUT_DIR, "recipe_binary_labels_filtered.csv"), index=False, encoding=ENCODING)
    merged.to_csv(
        os.path.join(OUTPUT_DIR, "recipe_features_merged_oav_logoav_reaction_with_labels_filtered.csv"),
        index=False,
        encoding=ENCODING,
    )
    train_df.to_csv(
        os.path.join(OUTPUT_DIR, "recipe_binary_classification_dataset_filtered.csv"),
        index=False,
        encoding=ENCODING,
    )
    minimal_df.to_csv(
        os.path.join(OUTPUT_DIR, "recipe_binary_classification_dataset_minimal_filtered.csv"),
        index=False,
        encoding=ENCODING,
    )
    oav_only_df.to_csv(
        os.path.join(OUTPUT_DIR, "recipe_binary_classification_dataset_oav_filtered.csv"),
        index=False,
        encoding=ENCODING,
    )
    logoav_only_df.to_csv(
        os.path.join(OUTPUT_DIR, "recipe_binary_classification_dataset_logoav_filtered.csv"),
        index=False,
        encoding=ENCODING,
    )
    summary.to_csv(
        os.path.join(OUTPUT_DIR, "recipe_binary_label_summary_filtered.csv"),
        index=False,
        encoding=ENCODING,
    )

    print("Done.")
    print(os.path.join(OUTPUT_DIR, "recipe_binary_classification_dataset_minimal_filtered.csv"))
    print(os.path.join(OUTPUT_DIR, "recipe_binary_classification_dataset_oav_filtered.csv"))
    print(os.path.join(OUTPUT_DIR, "recipe_binary_classification_dataset_logoav_filtered.csv"))


if __name__ == "__main__":
    build_final_dataset()
