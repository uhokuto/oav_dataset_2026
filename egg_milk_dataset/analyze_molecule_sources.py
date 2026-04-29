
import os
import re
import argparse
from typing import List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import japanize_matplotlib

def read_csv_auto(path: str) -> pd.DataFrame:
    errs = []
    for enc in ["utf-8-sig", "cp932", "utf-8"]:
        try:
            return pd.read_csv(path, encoding=enc)
        except Exception as e:
            errs.append(f"{enc}: {e}")
    raise RuntimeError("Could not read CSV:\n" + "\n".join(errs))


def normalize_text(s):
    if pd.isna(s):
        return ""
    s = str(s).strip()
    s = s.replace("\u3000", " ")
    s = re.sub(r"\s+", " ", s)
    return s


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def extract_cluster_ids(df_eff: pd.DataFrame) -> List[int]:
    cols = [c for c in df_eff.columns if re.fullmatch(r"cluster\d+_w", c)]
    if not cols:
        raise ValueError("No cluster weight columns like cluster0_w found.")
    return sorted([int(re.findall(r"\d+", c)[0]) for c in cols])


def extract_feature_names_from_effective(df_eff: pd.DataFrame) -> List[str]:
    z_cols = [c for c in df_eff.columns if c.endswith("_z")]
    if not z_cols:
        raise ValueError("No *_z columns found in effective CSV.")
    return [c[:-2] for c in z_cols]


def build_ing_compound_table(df_ic: pd.DataFrame) -> pd.DataFrame:
    req = {"canonical", "compound_name", "mg_per_g"}
    miss = req - set(df_ic.columns)
    if miss:
        raise ValueError(f"ingredient-compound CSV missing columns: {sorted(miss)}")
    out = df_ic.copy()
    out["canonical"] = out["canonical"].map(normalize_text)
    out["compound_name"] = out["compound_name"].map(normalize_text)
    out["mg_per_g"] = pd.to_numeric(out["mg_per_g"], errors="coerce")
    out = out[
        (out["canonical"] != "") &
        (out["compound_name"] != "") &
        out["mg_per_g"].notna() &
        (out["mg_per_g"] > 0)
    ].copy()
    out = out.groupby(["canonical", "compound_name"], as_index=False)["mg_per_g"].max()
    return out


def weighted_cluster_ingredient_means(df_eff: pd.DataFrame, df_grams: pd.DataFrame, df_ic: pd.DataFrame, cluster_ids: List[int]):
    eff = df_eff.copy()
    grams = df_grams.copy()

    if "recipe_id" not in eff.columns:
        raise ValueError("effective_csv must contain recipe_id for source decomposition.")
    if "recipe_id" not in grams.columns:
        raise ValueError("grams_csv must contain recipe_id.")

    eff["recipe_id"] = eff["recipe_id"].astype(str)
    grams["recipe_id"] = grams["recipe_id"].astype(str)

    valid_ingredients = set(df_ic["canonical"].dropna().astype(str).map(normalize_text).unique().tolist())

    candidate_cols = [c for c in grams.columns if c not in ["recipe_id", "title"]]
    grams_cols = [c for c in candidate_cols if normalize_text(c) in valid_ingredients]

    for c in grams_cols:
        grams[c] = pd.to_numeric(grams[c], errors="coerce").fillna(0.0)

    merged = eff[["recipe_id"] + [f"cluster{k}_w" for k in cluster_ids]].merge(
        grams[["recipe_id"] + grams_cols], on="recipe_id", how="inner"
    )

    rows = []
    for k in cluster_ids:
        q = pd.to_numeric(merged[f"cluster{k}_w"], errors="coerce").fillna(0.0).to_numpy()
        denom = max(q.sum(), 1e-12)
        for ing in grams_cols:
            vals = pd.to_numeric(merged[ing], errors="coerce").fillna(0.0).to_numpy()
            rows.append({
                "cluster": k,
                "ingredient": ing,
                "mean_amount_weighted_by_q": float((q * vals).sum() / denom),
                "nonzero_recipe_count": int((vals > 0).sum()),
            })
    out = pd.DataFrame(rows)
    out["rank_in_cluster"] = out.groupby("cluster")["mean_amount_weighted_by_q"].rank(
        ascending=False, method="first"
    )
    diag = pd.DataFrame({
        "all_candidate_columns": candidate_cols,
        "is_valid_ingredient": [normalize_text(c) in valid_ingredients for c in candidate_cols]
    })
    return out.sort_values(["cluster", "mean_amount_weighted_by_q"], ascending=[True, False]), diag


def select_top_features_for_source_analysis(
    df_source_features: pd.DataFrame,
    feature_col: str,
    cluster_col: str,
    score_col: str,
    topn: int
) -> pd.DataFrame:
    tmp = df_source_features.copy()
    tmp = tmp.sort_values([cluster_col, score_col], ascending=[True, False]).copy()
    tmp["rank_in_cluster"] = tmp.groupby(cluster_col)[score_col].rank(ascending=False, method="first")
    return tmp[tmp["rank_in_cluster"] <= topn].copy()


def compute_cluster_molecule_source_composition(
    df_cluster_ing_mean: pd.DataFrame,
    df_ing_comp: pd.DataFrame,
    df_top_features: pd.DataFrame,
    molecule_col: str = "feature",
    cluster_col: str = "cluster",
) -> pd.DataFrame:
    a = df_cluster_ing_mean.rename(columns={"ingredient": "canonical"}).copy()
    a["canonical"] = a["canonical"].map(normalize_text)

    b = df_ing_comp.copy()
    c = df_top_features[[cluster_col, molecule_col]].drop_duplicates().copy()
    c[molecule_col] = c[molecule_col].map(normalize_text)

    merged = c.merge(a, on=cluster_col, how="left").merge(
        b, left_on=["canonical", molecule_col], right_on=["canonical", "compound_name"], how="left"
    )
    merged["mg_per_g"] = pd.to_numeric(merged["mg_per_g"], errors="coerce").fillna(0.0)
    merged["source_mass"] = merged["mean_amount_weighted_by_q"] * merged["mg_per_g"]

    grp = merged.groupby([cluster_col, molecule_col])["source_mass"].transform("sum")
    merged["source_ratio"] = np.where(grp > 0, merged["source_mass"] / grp, 0.0)

    merged["source_rank_within_molecule"] = merged.groupby([cluster_col, molecule_col])["source_ratio"].rank(
        ascending=False, method="first"
    )

    out_cols = [
        cluster_col, molecule_col, "canonical", "mean_amount_weighted_by_q", "mg_per_g",
        "source_mass", "source_ratio", "source_rank_within_molecule"
    ]
    return merged[out_cols].sort_values([cluster_col, molecule_col, "source_ratio"], ascending=[True, True, False])


def plot_top_ingredients(df_cluster_ing_mean: pd.DataFrame, outdir: str, topn_ingredients: int):
    for k, sub in df_cluster_ing_mean.groupby("cluster"):
        top = sub.sort_values("mean_amount_weighted_by_q", ascending=False).head(topn_ingredients).iloc[::-1]
        plt.figure(figsize=(8, max(4, 0.34 * len(top))))
        plt.barh(top["ingredient"], top["mean_amount_weighted_by_q"])
        plt.xlabel("weighted mean amount (g)")
        plt.title(f"Cluster {k}: top ingredients")
        plt.tight_layout()
        plt.savefig(os.path.join(outdir, f"cluster{k}_top{topn_ingredients}_ingredients.png"), dpi=160)
        plt.close()


def plot_molecule_source_stacks(
    df_source_comp: pd.DataFrame,
    outdir: str,
    topn_molecules: int,
    topn_ingredients_per_molecule: int = 5,
    molecule_col: str = "feature",
    cluster_col: str = "cluster",
):
    for k, subk in df_source_comp.groupby(cluster_col):
        mol_order = (
            subk.groupby(molecule_col)["source_mass"].sum()
            .sort_values(ascending=False)
            .head(topn_molecules).index.tolist()
        )
        subk = subk[subk[molecule_col].isin(mol_order)].copy()
        ingredient_names = set()
        bars = {}
        for mol in mol_order:
            part = subk[subk[molecule_col] == mol].sort_values("source_ratio", ascending=False).head(topn_ingredients_per_molecule)
            ingredient_names.update(part["canonical"].tolist())
        ingredient_names = sorted(ingredient_names)
        for ing in ingredient_names:
            bars[ing] = []
        others = []
        for mol in mol_order:
            part = subk[subk[molecule_col] == mol].sort_values("source_ratio", ascending=False)
            keep = part.head(topn_ingredients_per_molecule)
            used = keep["source_ratio"].sum()
            for ing in ingredient_names:
                vals = keep.loc[keep["canonical"] == ing, "source_ratio"]
                bars[ing].append(float(vals.iloc[0]) if len(vals) else 0.0)
            others.append(max(0.0, float(1.0 - used)))

        if len(mol_order) == 0:
            continue

        plt.figure(figsize=(max(10, 0.55 * len(mol_order) + 2), 6))
        bottom = np.zeros(len(mol_order))
        for ing in ingredient_names:
            vals = np.array(bars[ing], dtype=float)
            plt.bar(range(len(mol_order)), vals, bottom=bottom, label=ing)
            bottom += vals
        if np.any(np.array(others) > 1e-8):
            plt.bar(range(len(mol_order)), others, bottom=bottom, label="other_ingredients")
        plt.xticks(range(len(mol_order)), mol_order, rotation=55, ha="right")
        plt.ylim(0, 1.0)
        plt.ylabel("ingredient source ratio")
        plt.title(f"Cluster {k}: source composition of top molecules")
        plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
        plt.tight_layout()
        plt.savefig(os.path.join(outdir, f"cluster{k}_top{topn_molecules}_molecule_source_stacks.png"), dpi=160)
        plt.close()


def plot_molecule_source_mass_stacks(
    df_source_comp: pd.DataFrame,
    outdir: str,
    topn_molecules: int,
    topn_ingredients_per_molecule: int = 5,
    molecule_col: str = "feature",
    cluster_col: str = "cluster",
):
    for k, subk in df_source_comp.groupby(cluster_col):
        mol_order = (
            subk.groupby(molecule_col)["source_mass"].sum()
            .sort_values(ascending=False)
            .head(topn_molecules).index.tolist()
        )
        subk = subk[subk[molecule_col].isin(mol_order)].copy()
        ingredient_names = set()
        bars = {}
        for mol in mol_order:
            part = subk[subk[molecule_col] == mol].sort_values("source_mass", ascending=False).head(topn_ingredients_per_molecule)
            ingredient_names.update(part["canonical"].tolist())
        ingredient_names = sorted(ingredient_names)
        for ing in ingredient_names:
            bars[ing] = []
        others = []
        for mol in mol_order:
            part = subk[subk[molecule_col] == mol].sort_values("source_mass", ascending=False)
            keep = part.head(topn_ingredients_per_molecule)
            used = keep["source_mass"].sum()
            total = part["source_mass"].sum()
            for ing in ingredient_names:
                vals = keep.loc[keep["canonical"] == ing, "source_mass"]
                bars[ing].append(float(vals.iloc[0]) if len(vals) else 0.0)
            others.append(max(0.0, float(total - used)))

        if len(mol_order) == 0:
            continue

        plt.figure(figsize=(max(10, 0.55 * len(mol_order) + 2), 6))
        bottom = np.zeros(len(mol_order))
        for ing in ingredient_names:
            vals = np.array(bars[ing], dtype=float)
            plt.bar(range(len(mol_order)), vals, bottom=bottom, label=ing)
            bottom += vals
        if np.any(np.array(others) > 1e-12):
            plt.bar(range(len(mol_order)), others, bottom=bottom, label="other_ingredients")
        plt.xticks(range(len(mol_order)), mol_order, rotation=55, ha="right")
        plt.ylabel("source mass proxy = mean_amount * mg_per_g")
        plt.title(f"Cluster {k}: source mass composition of top molecules")
        plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
        plt.tight_layout()
        plt.savefig(os.path.join(outdir, f"cluster{k}_top{topn_molecules}_molecule_source_mass_stacks.png"), dpi=160)
        plt.close()


def make_manifest(outdir: str):
    txt = """# Outputs

- cluster_ingredient_mean_weighted.csv
- grams_column_diagnostics.csv
- cluster_top_molecules_for_source.csv
- cluster_top_molecule_source_composition.csv

Figures:
- cluster{k}_top15_ingredients.png
- cluster{k}_top30_molecule_source_stacks.png
- cluster{k}_top30_molecule_source_mass_stacks.png
"""
    with open(os.path.join(outdir, "README_outputs.md"), "w", encoding="utf-8") as f:
        f.write(txt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--effective_csv", default="effective_feature_toy_inputdep.csv")
    ap.add_argument("--grams_csv", default="./correlation_tables/recipe_grams_whitelist_composition_labeled_wide.csv")
    ap.add_argument("--ingredient_compound_csv", default="../compound_scraping/vcf_ingred_compound_tables/vcf_ingredient_compounds_long.csv")
    ap.add_argument("--top_features_csv", default="", help="Optional top-feature CSV to define molecules for source analysis.")
    ap.add_argument("--output_dir", default="ingredients_ratio_incompounds")
    ap.add_argument("--topn_molecules", type=int, default=30)
    ap.add_argument("--topn_ingredients", type=int, default=20)
    ap.add_argument("--topn_ingredients_per_molecule", type=int, default=5)
    args = ap.parse_args()

    ensure_dir(args.output_dir)

    df_eff = read_csv_auto(args.effective_csv)
    df_grams = read_csv_auto(args.grams_csv)
    df_ic_raw = read_csv_auto(args.ingredient_compound_csv)
    df_ic = build_ing_compound_table(df_ic_raw)

    cluster_ids = extract_cluster_ids(df_eff)
    feature_names = extract_feature_names_from_effective(df_eff)

    df_cluster_ing_mean, diag_cols = weighted_cluster_ingredient_means(df_eff, df_grams, df_ic, cluster_ids)
    df_cluster_ing_mean.to_csv(
        os.path.join(args.output_dir, "cluster_ingredient_mean_weighted.csv"),
        index=False, encoding="utf-8-sig"
    )
    diag_cols.to_csv(
        os.path.join(args.output_dir, "grams_column_diagnostics.csv"),
        index=False, encoding="utf-8-sig"
    )

    if args.top_features_csv:
        df_top = read_csv_auto(args.top_features_csv)
        if "feature" not in df_top.columns and "compound_name" in df_top.columns:
            df_top = df_top.rename(columns={"compound_name": "feature"})
        need = {"cluster", "feature"}
        miss = need - set(df_top.columns)
        if miss:
            raise ValueError(f"top_features_csv missing columns: {sorted(miss)}")
        if "effective_z_mean" in df_top.columns:
            score_col = "effective_z_mean"
        elif "gate_mean_weighted_by_q" in df_top.columns:
            score_col = "gate_mean_weighted_by_q"
        elif "mean_abs_contribution" in df_top.columns:
            score_col = "mean_abs_contribution"
        elif "positive_mass" in df_top.columns:
            score_col = "positive_mass"
        else:
            df_top = df_top.copy()
            df_top["tmp_rank"] = df_top.groupby("cluster").cumcount() + 1
            df_top = df_top[df_top["tmp_rank"] <= args.topn_molecules].copy()
            score_col = None
        if score_col is not None:
            df_top = select_top_features_for_source_analysis(
                df_top, feature_col="feature", cluster_col="cluster", score_col=score_col, topn=args.topn_molecules
            )
    else:
        rows = []
        for k in cluster_ids:
            q = pd.to_numeric(df_eff[f"cluster{k}_w"], errors="coerce").fillna(0.0).to_numpy()
            for f in feature_names:
                z = pd.to_numeric(df_eff[f"{f}_z"], errors="coerce").fillna(0.0).to_numpy()
                rows.append({
                    "cluster": k,
                    "feature": f,
                    "effective_z_mean": float((q * z).sum() / max(q.sum(), 1e-12)),
                })
        df_top = pd.DataFrame(rows)
        df_top = select_top_features_for_source_analysis(
            df_top, feature_col="feature", cluster_col="cluster", score_col="effective_z_mean", topn=args.topn_molecules
        )

    df_top["feature"] = df_top["feature"].map(normalize_text)
    df_top.to_csv(
        os.path.join(args.output_dir, "cluster_top_molecules_for_source.csv"),
        index=False, encoding="utf-8-sig"
    )

    df_source = compute_cluster_molecule_source_composition(
        df_cluster_ing_mean=df_cluster_ing_mean,
        df_ing_comp=df_ic,
        df_top_features=df_top,
        molecule_col="feature",
        cluster_col="cluster",
    )
    df_source.to_csv(
        os.path.join(args.output_dir, "cluster_top_molecule_source_composition.csv"),
        index=False, encoding="utf-8-sig"
    )

    plot_top_ingredients(df_cluster_ing_mean, args.output_dir, args.topn_ingredients)
    plot_molecule_source_stacks(
        df_source_comp=df_source,
        outdir=args.output_dir,
        topn_molecules=args.topn_molecules,
        topn_ingredients_per_molecule=args.topn_ingredients_per_molecule,
        molecule_col="feature",
        cluster_col="cluster",
    )
    plot_molecule_source_mass_stacks(
        df_source_comp=df_source,
        outdir=args.output_dir,
        topn_molecules=args.topn_molecules,
        topn_ingredients_per_molecule=args.topn_ingredients_per_molecule,
        molecule_col="feature",
        cluster_col="cluster",
    )

    diag = pd.DataFrame([{
        "n_clusters": len(cluster_ids),
        "n_features_in_effective": len(feature_names),
        "n_selected_top_molecules": len(df_top),
        "n_valid_ingredients": df_cluster_ing_mean["ingredient"].nunique(),
        "n_ingredient_compound_rows": len(df_ic),
        "n_source_rows": len(df_source),
        "has_recipe_id": int("recipe_id" in df_eff.columns),
    }])
    diag.to_csv(os.path.join(args.output_dir, "source_analysis_diagnostics.csv"), index=False, encoding="utf-8-sig")

    make_manifest(args.output_dir)
    print("Done.")
    print("Saved:", os.path.join(args.output_dir, "cluster_top_molecule_source_composition.csv"))


if __name__ == "__main__":
    main()
