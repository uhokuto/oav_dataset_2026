import os
from typing import List, Optional

import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = BASE_DIR
ENCODING = "utf-8-sig"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Inputs
AMOUNT_BOW_CSV_CANDIDATES = [
    os.path.join(BASE_DIR, "../normalized_ingred_dataset/pudding_amounts_bow.csv"),
]
REACTION_FEATURES_CSV_CANDIDATES = [
    os.path.join(BASE_DIR, "../recipe_step_feature/reaction_features_filtered.csv"),
]
PUDDING_CORE_CSV_CANDIDATES = [
    os.path.join(BASE_DIR, "../recipe_filter/pudding_core_recipes.csv"),
]

HIGH_THRESHOLD = 10
LOW_MIN = 1
LOW_MAX = 1

LABEL_COLS_BASE = [
    "recipe_id",
    "title",
    "tsukurepo_count",
    "label_high",
    "label_low",
    "is_binary_target",
    "y_binary",
]

# Keep these reaction columns if present.
REACTION_COLS = [
    "egg_base_g", "dairy_total_g", "soy_total_g",
    "protein_base", "gelling_agent_total_g", "sweetener_total_g", "砂糖_g",
    "sugar_present", "protein_present", "sugar_only_present",
    "bake_flag", "steam_flag", "cool_flag", "heat_flag", "caramel_process_flag",
    "steps_found", "n_steps", "protein_coagulation_state",
    "protein_release_inhibition_score", "gel_release_inhibition_score",
    "maillard_flag", "caramel_flag",
]


def resolve_existing_path(candidates: List[str], name: str, required: bool = True) -> Optional[str]:
    for path in candidates:
        if os.path.exists(path):
            return path
    if required:
        joined = "\n".join(candidates)
        raise FileNotFoundError(f"{name} not found. Tried:\n{joined}")
    return None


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


def ensure_title(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "title" not in df.columns:
        for cand in ["recipe_title", "name"]:
            if cand in df.columns:
                df = df.rename(columns={cand: "title"})
                break
    if "title" not in df.columns:
        df["title"] = ""
    df["title"] = df["title"].fillna("").astype(str)
    return df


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
    df_core = ensure_title(df_core)
    if "tsukurepo_count" not in df_core.columns:
        raise ValueError("pudding_core_recipes.csv must contain tsukurepo_count")

    out = df_core.copy()
    out["tsukurepo_count"] = pd.to_numeric(out["tsukurepo_count"], errors="coerce")
    out["label_high"] = (out["tsukurepo_count"] >= high_threshold).astype(int)
    out["label_low"] = (
        (out["tsukurepo_count"] >= low_min) &
        (out["tsukurepo_count"] <= low_max)
    ).astype(int)
    out["is_binary_target"] = ((out["label_high"] == 1) | (out["label_low"] == 1)).astype(int)
    out["y_binary"] = np.where(
        out["label_high"] == 1,
        1,
        np.where(out["label_low"] == 1, 0, np.nan),
    )
    keep_cols = [c for c in LABEL_COLS_BASE if c in out.columns]
    return out[keep_cols].copy()


def fill_numeric_except_labels(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    non_fill_cols = set(LABEL_COLS_BASE)
    for c in df.columns:
        if c not in non_fill_cols and pd.api.types.is_numeric_dtype(df[c]):
            df[c] = df[c].fillna(0.0)
    return df


def build_final_dataset(include_reaction: bool = True) -> None:
    amount_path = resolve_existing_path(AMOUNT_BOW_CSV_CANDIDATES, "AMOUNT_BOW_CSV")
    core_path = resolve_existing_path(PUDDING_CORE_CSV_CANDIDATES, "PUDDING_CORE_CSV")
    reaction_path = resolve_existing_path(REACTION_FEATURES_CSV_CANDIDATES, "REACTION_FEATURES_CSV", required=False)

    df_amt = ensure_title(ensure_recipe_id(load_csv(amount_path), "pudding_amounts_bow.csv"))
    df_core = ensure_title(ensure_recipe_id(load_csv(core_path), "pudding_core_recipes.csv"))
    df_react = None
    if include_reaction and reaction_path is not None:
        df_react = ensure_title(ensure_recipe_id(load_csv(reaction_path), "reaction_features_filtered.csv"))

    label_df = build_binary_label(df_core, HIGH_THRESHOLD, LOW_MIN, LOW_MAX)

    # Ingredient columns = all non-id/title columns in amount BoW.
    ingredient_cols = [c for c in df_amt.columns if c not in {"recipe_id", "title"}]
    amount_df = df_amt[["recipe_id", "title"] + ingredient_cols].copy()

    merged = amount_df.merge(label_df, on="recipe_id", how="left", suffixes=("", "_label"))
    merged = merge_title_safely(merged, "title_label")

    reaction_cols_used: List[str] = []
    if df_react is not None:
        reaction_cols_used = [c for c in REACTION_COLS if c in df_react.columns]
        react_small = df_react[["recipe_id", "title"] + reaction_cols_used].copy()
        # prefix reaction columns to avoid collisions with ingredient names
        rename_map = {c: f"reaction__{c}" for c in reaction_cols_used}
        react_small = react_small.rename(columns=rename_map)
        reaction_cols_used = [rename_map[c] for c in reaction_cols_used]
        merged = merged.merge(react_small, on="recipe_id", how="left", suffixes=("", "_reaction"))
        merged = merge_title_safely(merged, "title_reaction")

    train_df = merged[merged["is_binary_target"] == 1].copy()
    train_df = fill_numeric_except_labels(train_df)

    label_cols_fixed = [c for c in LABEL_COLS_BASE if c in train_df.columns]
    ingredient_cols_fixed = [c for c in ingredient_cols if c in train_df.columns]
    final_cols = label_cols_fixed + ingredient_cols_fixed + reaction_cols_used
    final_cols = list(dict.fromkeys(final_cols))
    final_df = train_df[final_cols].copy()

    # Also save a no-reaction version for ablation.
    no_reaction_cols = label_cols_fixed + ingredient_cols_fixed
    no_reaction_cols = list(dict.fromkeys(no_reaction_cols))
    final_no_reaction_df = train_df[no_reaction_cols].copy()

    summary = pd.DataFrame([{
        "high_threshold": HIGH_THRESHOLD,
        "low_min": LOW_MIN,
        "low_max": LOW_MAX,
        "n_total_recipes_in_amount_bow": len(df_amt),
        "n_total_recipes_in_core": len(df_core),
        "n_total_recipes_in_reaction": len(df_react) if df_react is not None else 0,
        "include_reaction": int(df_react is not None),
        "n_merged_rows_before_binary_filter": len(merged),
        "n_high": int((label_df["label_high"] == 1).sum()),
        "n_low": int((label_df["label_low"] == 1).sum()),
        "n_binary_target": int((label_df["is_binary_target"] == 1).sum()),
        "n_train_rows_after_filter": len(train_df),
        "n_ingredient_features": len(ingredient_cols_fixed),
        "n_reaction_features": len(reaction_cols_used),
        "n_total_columns_with_reaction": len(final_df.columns),
        "n_total_columns_without_reaction": len(final_no_reaction_df.columns),
        "amount_bow_csv": amount_path,
        "reaction_features_csv": reaction_path if df_react is not None else "",
        "pudding_core_csv": core_path,
    }])

    pd.DataFrame({"ingredient_feature": ingredient_cols_fixed}).to_csv(
        os.path.join(OUTPUT_DIR, "ingredient_amount_feature_columns.csv"), index=False, encoding=ENCODING
    )
    pd.DataFrame({"reaction_feature": reaction_cols_used}).to_csv(
        os.path.join(OUTPUT_DIR, "reaction_feature_columns_from_amount_dataset.csv"), index=False, encoding=ENCODING
    )

    label_df.to_csv(
        os.path.join(OUTPUT_DIR, "recipe_binary_labels_from_amounts.csv"), index=False, encoding=ENCODING
    )
    merged.to_csv(
        os.path.join(OUTPUT_DIR, "recipe_amount_features_merged_with_labels.csv"),
        index=False,
        encoding=ENCODING,
    )
    final_no_reaction_df.to_csv(
        os.path.join(OUTPUT_DIR, "recipe_binary_classification_dataset_amounts_only.csv"),
        index=False,
        encoding=ENCODING,
    )
    final_df.to_csv(
        os.path.join(OUTPUT_DIR, "recipe_binary_classification_dataset_amounts_with_reaction.csv"),
        index=False,
        encoding=ENCODING,
    )
    summary.to_csv(
        os.path.join(OUTPUT_DIR, "recipe_binary_label_summary_from_amounts.csv"),
        index=False,
        encoding=ENCODING,
    )

    print("Done.")
    print(os.path.join(OUTPUT_DIR, "recipe_binary_classification_dataset_amounts_only.csv"))
    print(os.path.join(OUTPUT_DIR, "recipe_binary_classification_dataset_amounts_with_reaction.csv"))


if __name__ == "__main__":
    # Default: include reaction features if reaction_features_filtered.csv exists.
    build_final_dataset(include_reaction=False)
