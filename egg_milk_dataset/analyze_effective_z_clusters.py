
import os
import re
import argparse
from typing import Dict, List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

try:
    import japanize_matplotlib  # noqa: F401
except Exception:
    pass


ENCODINGS = ["utf-8-sig", "cp932", "utf-8"]


def read_csv_auto(path: str) -> pd.DataFrame:
    errors = []
    for enc in ENCODINGS:
        try:
            return pd.read_csv(path, encoding=enc)
        except Exception as e:
            errors.append(f"{enc}: {e}")
    raise RuntimeError("Could not read CSV with tried encodings:\n" + "\n".join(errors))


def normalize_text(s) -> str:
    if pd.isna(s):
        return ""
    s = str(s)
    s = s.replace("\u3000", " ").strip()
    s = re.sub(r"\s+", " ", s)
    return s


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def save_csv(df: pd.DataFrame, outdir: str, name: str):
    df.to_csv(os.path.join(outdir, name), index=False, encoding="utf-8-sig")


def extract_feature_names_from_z(df_eff: pd.DataFrame) -> List[str]:
    z_cols = [c for c in df_eff.columns if c.endswith("_z")]
    if not z_cols:
        raise ValueError("No *_z columns found. This script expects effective-feature columns like xxx_z.")
    return [c[:-2] for c in z_cols]


def compute_predcluster_centroid_on_effective_z(df_eff: pd.DataFrame, feature_names: List[str]) -> pd.DataFrame:
    rows = []
    pred = pd.to_numeric(df_eff["pred_cluster"], errors="coerce").astype("Int64")
    z_cols = [f"{f}_z" for f in feature_names]

    work = df_eff.copy()
    for c in z_cols:
        work[c] = pd.to_numeric(work[c], errors="coerce").fillna(0.0)

    cluster_ids = sorted([int(x) for x in pred.dropna().unique().tolist()])
    for k in cluster_ids:
        sub = work[pred == k]
        if len(sub) == 0:
            continue
        means = sub[z_cols].mean(axis=0)
        abs_means = sub[z_cols].abs().mean(axis=0)
        medians = sub[z_cols].median(axis=0)
        nonzero_rate = (sub[z_cols] != 0).mean(axis=0)
        for feat in feature_names:
            rows.append({
                "cluster": k,
                "feature": feat,
                "effective_z_mean": float(means[f"{feat}_z"]),
                "effective_z_abs_mean": float(abs_means[f"{feat}_z"]),
                "effective_z_median": float(medians[f"{feat}_z"]),
                "nonzero_rate": float(nonzero_rate[f"{feat}_z"]),
                "n_samples_in_cluster": int(len(sub)),
            })
    out = pd.DataFrame(rows)
    out["rank_by_mean"] = out.groupby("cluster")["effective_z_mean"].rank(ascending=False, method="first")
    out["rank_by_abs_mean"] = out.groupby("cluster")["effective_z_abs_mean"].rank(ascending=False, method="first")
    return out.sort_values(["cluster", "effective_z_mean"], ascending=[True, False]).reset_index(drop=True)


def plot_topn_features_by_cluster(df_centroid: pd.DataFrame, outdir: str, topn: int, sort_key: str = "effective_z_mean"):
    cluster_ids = sorted(df_centroid["cluster"].unique().tolist())
    top_by_cluster = []
    global_max = 0.0

    for k in cluster_ids:
        sub = df_centroid[df_centroid["cluster"] == k].sort_values(sort_key, ascending=False).head(topn).copy()
        top_by_cluster.append(sub)
        if len(sub):
            global_max = max(global_max, float(sub[sort_key].max()))

    n = len(cluster_ids)
    fig, axes = plt.subplots(1, n, figsize=(6*n, max(6, 0.3*topn + 2)), sharex=True)
    if n == 1:
        axes = [axes]

    for ax, k, sub in zip(axes, cluster_ids, top_by_cluster):
        sub = sub.iloc[::-1]
        ax.barh(sub["feature"], sub[sort_key])
        ax.set_title(f"Cluster {k}")
        ax.set_xlabel(sort_key)
        ax.set_xlim(0, global_max * 1.08 if global_max > 0 else 1.0)
        ax.grid(axis="x", alpha=0.25)

    fig.suptitle(f"Top {topn} features by cluster ({sort_key})", y=0.98)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, f"cluster_top{topn}_features_subplots.png"), dpi=180, bbox_inches="tight")
    plt.close(fig)


def prepare_meta(df_meta: pd.DataFrame) -> pd.DataFrame:
    meta = df_meta.copy()
    for c in ["compound_name", "structure_category", "aroma_primary", "aroma_secondary"]:
        if c in meta.columns:
            meta[c] = meta[c].map(normalize_text)
    keep = [c for c in ["compound_name", "structure_category", "aroma_primary", "aroma_secondary", "aroma_tags", "pubchem_title", "iupac_name"] if c in meta.columns]
    if "compound_name" not in keep:
        raise ValueError("compound_meta_csv must contain compound_name")
    meta = meta[keep].drop_duplicates(subset=["compound_name"])
    return meta


def attach_metadata(df_centroid: pd.DataFrame, df_meta: pd.DataFrame) -> pd.DataFrame:
    left = df_centroid.copy()
    left["feature_norm"] = left["feature"].map(normalize_text)
    meta = prepare_meta(df_meta)
    meta["compound_name_norm"] = meta["compound_name"].map(normalize_text)
    out = left.merge(meta, left_on="feature_norm", right_on="compound_name_norm", how="left")
    out["meta_matched"] = out["compound_name"].notna().astype(int)
    return out


def summarize_structure_for_topn(df_with_meta: pd.DataFrame, topn: int) -> pd.DataFrame:
    top = (
        df_with_meta.sort_values(["cluster", "effective_z_mean"], ascending=[True, False])
        .groupby("cluster", group_keys=False)
        .head(topn)
        .copy()
    )
    top["structure_category"] = top["structure_category"].fillna("unmatched")
    top["aroma_primary"] = top["aroma_primary"].fillna("unknown")
    top["aroma_secondary"] = top["aroma_secondary"].fillna("unknown")

    rows = []
    for (k, cat), sub in top.groupby(["cluster", "structure_category"]):
        score_sum = float(sub["effective_z_mean"].sum())
        # dominant aromas weighted by effective_z_mean
        pri = sub.groupby("aroma_primary")["effective_z_mean"].sum().sort_values(ascending=False)
        sec = sub.groupby("aroma_secondary")["effective_z_mean"].sum().sort_values(ascending=False)
        rows.append({
            "cluster": int(k),
            "structure_category": cat,
            "score_sum": score_sum,
            "n_features": int(len(sub)),
            "top_aroma_primary": pri.index[0] if len(pri) else "unknown",
            "top_aroma_primary_score": float(pri.iloc[0]) if len(pri) else 0.0,
            "top_aroma_secondary": sec.index[0] if len(sec) else "unknown",
            "top_aroma_secondary_score": float(sec.iloc[0]) if len(sec) else 0.0,
            "features_in_category": " | ".join(sub["feature"].astype(str).tolist()),
        })
    out = pd.DataFrame(rows)
    if len(out):
        out["share_in_cluster_topn"] = out.groupby("cluster")["score_sum"].transform(lambda x: x / x.sum() if x.sum() > 0 else 0.0)
    return out.sort_values(["cluster", "score_sum"], ascending=[True, False]).reset_index(drop=True)


def plot_structure_distribution_subplots(df_struct: pd.DataFrame, outdir: str):
    if len(df_struct) == 0:
        return
    cluster_ids = sorted(df_struct["cluster"].unique().tolist())
    categories = sorted(df_struct["structure_category"].fillna("unmatched").unique().tolist())

    n = len(cluster_ids)
    fig, axes = plt.subplots(1, n, figsize=(6*n, 5), sharey=True)
    if n == 1:
        axes = [axes]

    ymax = float(df_struct["score_sum"].max()) * 1.18 if len(df_struct) else 1.0

    for ax, k in zip(axes, cluster_ids):
        sub = df_struct[df_struct["cluster"] == k].set_index("structure_category")
        vals = [float(sub.loc[c, "score_sum"]) if c in sub.index else 0.0 for c in categories]
        ax.bar(categories, vals)
        ax.set_title(f"Cluster {k}")
        ax.set_ylim(0, ymax if ymax > 0 else 1.0)
        ax.tick_params(axis="x", rotation=45)
        ax.grid(axis="y", alpha=0.25)

        # annotate dominant primary aroma for each category
        for i, c in enumerate(categories):
            if c in sub.index:
                row = sub.loc[c]
                txt = str(row["top_aroma_primary"])
                if txt and txt != "unknown":
                    ax.text(i, vals[i] + ymax*0.02, txt, ha="center", va="bottom", rotation=90, fontsize=8)

    axes[0].set_ylabel("sum of effective_z_mean in top-N features")
    fig.suptitle("Structure-category distribution by cluster\n(annotation = dominant aroma_primary)", y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "cluster_structure_category_subplots.png"), dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--effective_csv", default="effective_feature_toy_inputdep.csv")
    ap.add_argument("--compound_meta_csv", default="../compound_flavor_profile/vcf_compounds_pubchem_structure_aroma_enriched.csv")
    ap.add_argument("--output_dir", default="./cluster_data")
    ap.add_argument("--topn_features", type=int, default=30)
    ap.add_argument("--sort_key", default="effective_z_mean", choices=["effective_z_mean", "effective_z_abs_mean"])
    args = ap.parse_args()

    ensure_dir(args.output_dir)

    df_eff = read_csv_auto(args.effective_csv)
    if "pred_cluster" not in df_eff.columns:
        raise ValueError("effective_csv must contain pred_cluster")

    df_meta = read_csv_auto(args.compound_meta_csv)

    feature_names = extract_feature_names_from_z(df_eff)

    # 1) pred_cluster別の重心
    df_centroid = compute_predcluster_centroid_on_effective_z(df_eff, feature_names)
    save_csv(df_centroid, args.output_dir, "cluster_centroid_effective_z.csv")

    # 2) topN特徴
    top_feats = (
        df_centroid.sort_values(["cluster", args.sort_key], ascending=[True, False])
        .groupby("cluster", group_keys=False)
        .head(args.topn_features)
        .copy()
    )
    save_csv(top_feats, args.output_dir, f"cluster_top{args.topn_features}_features.csv")
    plot_topn_features_by_cluster(df_centroid, args.output_dir, args.topn_features, sort_key=args.sort_key)

    # 3) metadata attach (compound-name fileが来たときに効く)
    df_with_meta = attach_metadata(df_centroid, df_meta)
    save_csv(df_with_meta, args.output_dir, "cluster_centroid_effective_z_with_metadata.csv")

    match_diag = pd.DataFrame([{
        "n_total_features": int(df_with_meta["feature"].nunique()),
        "n_matched_features": int(df_with_meta[df_with_meta["meta_matched"] == 1]["feature"].nunique()),
        "match_rate": float(df_with_meta[df_with_meta["meta_matched"] == 1]["feature"].nunique() / max(df_with_meta["feature"].nunique(), 1)),
    }])
    save_csv(match_diag, args.output_dir, "metadata_match_diagnostics.csv")

    # 4) structure category 集計
    df_struct = summarize_structure_for_topn(df_with_meta, args.topn_features)
    save_csv(df_struct, args.output_dir, f"cluster_structure_category_summary_top{args.topn_features}.csv")
    plot_structure_distribution_subplots(df_struct, args.output_dir)

    # 5) aroma summaries (CSV only)
    if len(df_with_meta):
        top_meta = (
            df_with_meta.sort_values(["cluster", args.sort_key], ascending=[True, False])
            .groupby("cluster", group_keys=False)
            .head(args.topn_features)
            .copy()
        )
        for aroma_col in ["aroma_primary", "aroma_secondary"]:
            if aroma_col in top_meta.columns:
                tmp = top_meta.copy()
                tmp[aroma_col] = tmp[aroma_col].fillna("unknown")
                aro = (
                    tmp.groupby(["cluster", aroma_col], as_index=False)["effective_z_mean"]
                    .sum()
                    .rename(columns={"effective_z_mean": "score_sum"})
                    .sort_values(["cluster", "score_sum"], ascending=[True, False])
                )
                save_csv(aro, args.output_dir, f"{aroma_col}_distribution_top{args.topn_features}.csv")

    with open(os.path.join(args.output_dir, "README_outputs.txt"), "w", encoding="utf-8") as f:
        f.write(
            "Main outputs:\n"
            "- cluster_centroid_effective_z.csv : pred_cluster別の *_z 重心\n"
            "- cluster_topN_features.csv : 各クラスタ上位特徴\n"
            "- cluster_topN_features_subplots.png : 各クラスタの上位特徴 subplot\n"
            "- cluster_centroid_effective_z_with_metadata.csv : metadata結合結果\n"
            "- metadata_match_diagnostics.csv : compound_nameとのmatch率\n"
            "- cluster_structure_category_summary_topN.csv : structure_category集計\n"
            "- cluster_structure_category_subplots.png : structure_category分布 subplot（注記=dominant aroma_primary）\n"
        )

    print("Done.")
    print("Features detected:", len(feature_names))
    print("Output dir:", args.output_dir)


if __name__ == "__main__":
    main()
