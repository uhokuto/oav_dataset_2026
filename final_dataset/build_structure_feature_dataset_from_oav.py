#!/usr/bin/env python3
import argparse
import os
from typing import List, Dict

import numpy as np
import pandas as pd

ENCODING = "utf-8-sig"

LABEL_COLS_BASE = [
    "recipe_id",
    "title",
    "tsukurepo_count",
    "label_high",
    "label_low",
    "is_binary_target",
    "y_binary",
]

REACTION_PREFIX = "reaction__"


def resolve_existing_path(candidates: List[str], label: str) -> str:
    for path in candidates:
        if path and os.path.exists(path):
            return path
    raise FileNotFoundError(f"{label} not found. Tried:\n" + "\n".join(candidates))


def sanitize_name(name: str) -> str:
    s = str(name).strip()
    s = s.replace("/", "_")
    s = s.replace("\\", "_")
    s = s.replace(" ", "_")
    s = s.replace("-", "_")
    s = s.replace(",", "_")
    s = s.replace("(", "")
    s = s.replace(")", "")
    s = s.replace("%", "pct")
    s = s.replace("+", "plus")
    while "__" in s:
        s = s.replace("__", "_")
    return s.strip("_")


def load_structure_map(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, encoding=ENCODING)
    required = {"compound_name", "structure_category"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"structure csv missing columns: {sorted(missing)}")

    out = df[["compound_name", "structure_category"]].copy()
    out["compound_name"] = out["compound_name"].astype(str)
    out["structure_category"] = out["structure_category"].fillna("missing").astype(str).str.strip()
    out.loc[out["structure_category"].eq(""), "structure_category"] = "missing"
    out = out.drop_duplicates(subset=["compound_name"], keep="first").reset_index(drop=True)
    return out


def infer_oav_feature_cols(df: pd.DataFrame) -> List[str]:
    label_cols = [c for c in LABEL_COLS_BASE if c in df.columns]
    reaction_cols = [c for c in df.columns if c.startswith(REACTION_PREFIX)]
    excluded = set(label_cols + reaction_cols)

    feat_cols = []
    for c in df.columns:
        if c in excluded:
            continue
        if pd.api.types.is_numeric_dtype(df[c]):
            feat_cols.append(c)
    return feat_cols


def aggregate_structure_features(
    df: pd.DataFrame,
    feature_cols: List[str],
    structure_map: pd.DataFrame,
    include_other: bool = False,
    include_missing: bool = False,
    include_counts: bool = True,
    include_max: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    col_map = structure_map.set_index("compound_name")["structure_category"].to_dict()

    used_rows = []
    cat_to_cols: Dict[str, List[str]] = {}

    for c in feature_cols:
        cat = col_map.get(c, "missing")
        if cat == "other" and not include_other:
            continue
        if cat == "missing" and not include_missing:
            continue
        cat_to_cols.setdefault(cat, []).append(c)
        used_rows.append({
            "compound_name": c,
            "structure_category": cat,
            "in_input_dataset": 1,
        })

    map_used_df = pd.DataFrame(used_rows)
    if map_used_df.empty:
        raise ValueError("No OAV feature columns were mapped to structure categories. Check input columns and mapping file.")

    base_cols = [c for c in LABEL_COLS_BASE if c in df.columns]
    reaction_cols = [c for c in df.columns if c.startswith(REACTION_PREFIX)]

    out = df[base_cols].copy() if base_cols else pd.DataFrame(index=df.index)

    for cat in sorted(cat_to_cols.keys()):
        cols = cat_to_cols[cat]
        arr = df[cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)

        cat_safe = sanitize_name(cat)

        out[f"oav_cat_sum__{cat_safe}"] = arr.sum(axis=1).astype(np.float32)

        if include_counts:
            out[f"oav_cat_nonzero_count__{cat_safe}"] = (arr > 0).sum(axis=1).astype(np.int32)

        if include_max:
            out[f"oav_cat_max__{cat_safe}"] = arr.max(axis=1).astype(np.float32)

    for c in reaction_cols:
        out[c] = df[c]

    return out, map_used_df


def build_summary(df_out: pd.DataFrame, map_used_df: pd.DataFrame, feature_cols: List[str]) -> pd.DataFrame:
    base_cols = [c for c in LABEL_COLS_BASE if c in df_out.columns]
    reaction_cols = [c for c in df_out.columns if c.startswith(REACTION_PREFIX)]
    structure_cols = [c for c in df_out.columns if c not in set(base_cols + reaction_cols)]

    by_cat = (
        map_used_df["structure_category"]
        .value_counts()
        .rename_axis("structure_category")
        .reset_index(name="n_compounds_used")
        .sort_values(["n_compounds_used", "structure_category"], ascending=[False, True])
        .reset_index(drop=True)
    )

    summary_main = pd.DataFrame([{
        "n_rows": len(df_out),
        "n_input_oav_features": len(feature_cols),
        "n_mapped_compounds_used": len(map_used_df),
        "n_structure_categories_used": map_used_df["structure_category"].nunique(),
        "n_output_structure_feature_columns": len(structure_cols),
        "n_reaction_columns_retained": len(reaction_cols),
    }])

    return summary_main, by_cat


def main():
    parser = argparse.ArgumentParser(
        description="Convert recipe-level OAV features into structure-category features."
    )
    parser.add_argument(
        "--input",
        default="recipe_binary_classification_dataset_oav_filtered.csv",
        help="Input dataset from build_final_binary_dataset_v5_split.py",
    )
    parser.add_argument(
        "--structure_csv",
        default="../compound_flavor_profile/vcf_compounds_pubchem_structure_aroma_enriched.csv",
        help="Compound-to-structure-category mapping CSV",
    )
    parser.add_argument(
        "--output",
        default="recipe_binary_classification_dataset_oav_structure_filtered.csv",
        help="Output dataset path",
    )
    parser.add_argument(
        "--mapping_output",
        default="oav_compound_to_structure_mapping_used.csv",
        help="Output CSV listing which compounds were mapped to which categories",
    )
    parser.add_argument(
        "--summary_output",
        default="recipe_binary_classification_dataset_oav_structure_summary.csv",
        help="Output summary CSV",
    )
    parser.add_argument(
        "--include_other",
        action="store_true",
        help="Include compounds mapped to structure_category='other'",
    )
    parser.add_argument(
        "--include_missing",
        action="store_true",
        help="Include compounds not found in the mapping file as structure_category='missing'",
    )
    parser.add_argument(
        "--no_counts",
        action="store_true",
        help="Do not add per-category nonzero count features",
    )
    parser.add_argument(
        "--include_max",
        action="store_true",
        help="Also add per-category max OAV features",
    )
    args = parser.parse_args()

    df = pd.read_csv(args.input, encoding=ENCODING)
    structure_map = load_structure_map(args.structure_csv)

    feature_cols = infer_oav_feature_cols(df)
    out_df, map_used_df = aggregate_structure_features(
        df=df,
        feature_cols=feature_cols,
        structure_map=structure_map,
        include_other=args.include_other,
        include_missing=args.include_missing,
        include_counts=not args.no_counts,
        include_max=args.include_max,
    )
    summary_main, by_cat = build_summary(out_df, map_used_df, feature_cols)

    out_df.to_csv(args.output, index=False, encoding=ENCODING)
    map_used_df.to_csv(args.mapping_output, index=False, encoding=ENCODING)

    with pd.ExcelWriter(args.summary_output.replace(".csv", ".xlsx")) as writer:
        summary_main.to_excel(writer, sheet_name="summary_main", index=False)
        by_cat.to_excel(writer, sheet_name="structure_breakdown", index=False)

    summary_main.to_csv(args.summary_output, index=False, encoding=ENCODING)

    print("Done.")
    print(f"input          : {args.input}")
    print(f"structure_csv  : {args.structure_csv}")
    print(f"output         : {args.output}")
    print(f"mapping_output : {args.mapping_output}")
    print(f"summary_output : {args.summary_output}")
    print()
    print(summary_main.to_string(index=False))
    print()
    print(by_cat.to_string(index=False))


if __name__ == "__main__":
    main()
