
import os
import re
import argparse
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def read_csv_auto(path: str) -> pd.DataFrame:
    errs = []
    for enc in ["utf-8-sig", "cp932", "utf-8"]:
        try:
            return pd.read_csv(path, encoding=enc)
        except Exception as e:
            errs.append(f"{enc}: {e}")
    raise RuntimeError("Failed to read CSV:\n" + "\n".join(errs))


def normalize_text(s):
    if pd.isna(s):
        return ""
    return str(s).strip()


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def extract_layout(df_eff: pd.DataFrame):
    weight_cols = [c for c in df_eff.columns if re.fullmatch(r"cluster\d+_w", c)]
    if not weight_cols:
        raise ValueError("No cluster weight columns like cluster0_w found.")
    cluster_ids = sorted([int(re.findall(r"\d+", c)[0]) for c in weight_cols])

    # z columns are the effective-feature columns after gating
    z_cols = [c for c in df_eff.columns if c.endswith("_z")]
    if not z_cols:
        raise ValueError("No *_z columns found.")
    feature_names = [c[:-2] for c in z_cols]

    gate_map = {}
    for k in cluster_ids:
        suffix = f"_c{k}"
        cols = [c for c in df_eff.columns if c.endswith(suffix)]
        if not cols:
            raise ValueError(f"No gate columns ending with {suffix} found.")
        gate_map[k] = cols

    # raw x columns are exact feature names when present
    raw_feature_cols = [f for f in feature_names if f in df_eff.columns]
    return cluster_ids, weight_cols, gate_map, feature_names, z_cols, raw_feature_cols


def infer_classifier_weights_from_state_dict(state_dict_path: str, feature_names: List[str], cluster_ids: List[int]) -> Tuple[np.ndarray, str]:
    """
    Tries to infer classifier weight vector(s) from a PyTorch state_dict.

    Returns
    -------
    W : ndarray
        Shape (K,D) or (1,D). If shared weight is found, shape is (1,D).
    desc : str
        Description of which parameter was used.
    """
    import torch

    state = torch.load(state_dict_path, map_location="cpu")
    if hasattr(state, "keys"):
        items = list(state.items())
    else:
        raise ValueError("Checkpoint must be a state_dict-like object.")

    D = len(feature_names)
    K = len(cluster_ids)

    candidates = []
    for name, tensor in items:
        arr = tensor.detach().cpu().numpy()
        shape = tuple(arr.shape)

        # shared linear weight (1, D) or (D,)
        if shape == (D,) or shape == (1, D):
            lname = name.lower()
            score = 0
            if "weight" in lname:
                score += 2
            if any(tok in lname for tok in ["cls", "classifier", "out", "logit", "fc", "linear"]):
                score += 3
            candidates.append((score, name, arr.reshape(1, D)))

        # expert-specific weights (K, D) or (K,1,D)
        if shape == (K, D):
            lname = name.lower()
            score = 0
            if "weight" in lname:
                score += 2
            if any(tok in lname for tok in ["cls", "classifier", "out", "expert", "logit", "fc", "linear"]):
                score += 3
            candidates.append((score + 1, name, arr))
        if len(shape) == 3 and shape[0] == K and shape[-1] == D:
            lname = name.lower()
            score = 0
            if "weight" in lname:
                score += 2
            if any(tok in lname for tok in ["cls", "classifier", "out", "expert", "logit", "fc", "linear"]):
                score += 3
            candidates.append((score, name, arr.reshape(K, D)))

    if not candidates:
        raise ValueError(
            f"Could not infer classifier weights from checkpoint. "
            f"Looked for shapes compatible with D={D}, K={K}. "
            f"Please provide --weight_csv instead."
        )

    candidates.sort(key=lambda x: (-x[0], x[1]))
    best = candidates[0]
    return best[2], best[1]


def load_weight_csv(weight_csv: str, feature_names: List[str], cluster_ids: List[int]) -> Tuple[np.ndarray, str]:
    df = read_csv_auto(weight_csv)
    cols = list(df.columns)

    # format A: feature + shared_weight
    if {"feature", "weight"}.issubset(cols):
        tmp = df.set_index("feature").reindex(feature_names)
        if tmp["weight"].isna().any():
            missing = tmp.index[tmp["weight"].isna()].tolist()[:10]
            raise ValueError(f"Missing features in weight CSV: {missing}")
        W = tmp["weight"].to_numpy(dtype=float).reshape(1, -1)
        return W, "weight_csv:shared"

    # format B: feature + cluster0_weight ...
    wanted = [f"cluster{k}_weight" for k in cluster_ids]
    if set(["feature"] + wanted).issubset(cols):
        tmp = df.set_index("feature").reindex(feature_names)
        if tmp[wanted].isna().any().any():
            raise ValueError("Some feature/cluster weights missing in weight CSV.")
        W = tmp[wanted].to_numpy(dtype=float).T
        return W, "weight_csv:per_cluster"

    raise ValueError(
        "Unsupported weight CSV format. Use either columns "
        "['feature','weight'] or ['feature','cluster0_weight', ...]."
    )


def add_compound_metadata(df: pd.DataFrame, df_meta: pd.DataFrame, feature_col: str = "feature") -> pd.DataFrame:
    meta = df_meta.copy()
    if "compound_name" not in meta.columns:
        raise ValueError("compound_meta_csv must contain 'compound_name'.")
    meta["compound_name"] = meta["compound_name"].map(normalize_text)
    keep_cols = [
        "compound_name", "structure_category", "aroma_primary", "aroma_secondary",
        "aroma_tags", "pubchem_title", "iupac_name"
    ]
    keep_cols = [c for c in keep_cols if c in meta.columns]
    meta = meta[keep_cols].drop_duplicates(subset=["compound_name"])
    out = df.copy()
    out[feature_col] = out[feature_col].map(normalize_text)
    return out.merge(meta, left_on=feature_col, right_on="compound_name", how="left")


def compute_sample_contributions(df_eff: pd.DataFrame, cluster_ids: List[int], feature_names: List[str], W: np.ndarray,
                                 use_raw_x_if_present: bool = False) -> pd.DataFrame:
    """
    contribution_{n,k,d} = q_{nk} * w_{k,d} * x_{nd} * s_{nkd}
    If W is shared with shape (1,D), uses same weight for all k.

    If raw x columns do not exist or use_raw_x_if_present=False, uses *_z columns directly:
        approx_contribution_{n,k,d} = q_{nk} * w_{k,d} * z_effective_{n,d}
    """
    out_rows = []
    has_raw = all(f in df_eff.columns for f in feature_names)
    use_raw = use_raw_x_if_present and has_raw

    q_mat = np.column_stack([
        pd.to_numeric(df_eff[f"cluster{k}_w"], errors="coerce").fillna(0.0).to_numpy()
        for k in cluster_ids
    ])

    pred_cluster = pd.to_numeric(df_eff.get("pred_cluster", np.nan), errors="coerce").fillna(-1).astype(int).to_numpy()

    z_map = {
        f: pd.to_numeric(df_eff[f"{f}_z"], errors="coerce").fillna(0.0).to_numpy()
        for f in feature_names
    }
    if use_raw:
        x_map = {
            f: pd.to_numeric(df_eff[f], errors="coerce").fillna(0.0).to_numpy()
            for f in feature_names
        }
    gate_map = {
        k: {
            f: pd.to_numeric(df_eff[f"{f}_c{k}"], errors="coerce").fillna(0.0).to_numpy()
            for f in feature_names
        }
        for k in cluster_ids
    }

    for ki, k in enumerate(cluster_ids):
        q = q_mat[:, ki]
        wk = W[0] if W.shape[0] == 1 else W[ki]
        for di, f in enumerate(feature_names):
            if use_raw:
                base = x_map[f] * gate_map[k][f]
            else:
                base = z_map[f]
            contrib = q * wk[di] * base

            out_rows.append({
                "cluster": k,
                "feature": f,
                "weight_used": float(wk[di]),
                "mean_contribution": float(np.mean(contrib)),
                "mean_abs_contribution": float(np.mean(np.abs(contrib))),
                "positive_mass": float(np.sum(np.clip(contrib, 0, None))),
                "negative_mass_abs": float(np.sum(np.clip(-contrib, 0, None))),
                "weighted_gate_mean": float(np.mean(q * gate_map[k][f])),
                "weighted_effective_mean": float(np.mean(q * z_map[f])),
                "hard_cluster_effective_mean": float(np.mean(z_map[f][pred_cluster == k])) if np.any(pred_cluster == k) else 0.0,
            })
    out = pd.DataFrame(out_rows)
    out["rank_by_abs_contrib"] = out.groupby("cluster")["mean_abs_contribution"].rank(
        ascending=False, method="first"
    )
    out["rank_by_positive_contrib"] = out.groupby("cluster")["positive_mass"].rank(
        ascending=False, method="first"
    )
    out["rank_by_negative_contrib"] = out.groupby("cluster")["negative_mass_abs"].rank(
        ascending=False, method="first"
    )
    return out.sort_values(["cluster", "mean_abs_contribution"], ascending=[True, False])


def summarize_structure(df_top: pd.DataFrame, value_col: str) -> pd.DataFrame:
    tmp = df_top.copy()
    tmp["structure_category"] = tmp["structure_category"].fillna("unknown").replace("", "unknown")
    out = (
        tmp.groupby(["cluster", "structure_category"], as_index=False)[value_col]
        .sum()
        .rename(columns={value_col: "value_sum"})
    )
    total = out.groupby("cluster")["value_sum"].transform("sum").replace(0, np.nan)
    out["share_in_cluster"] = out["value_sum"] / total
    return out.sort_values(["cluster", "value_sum"], ascending=[True, False])


def dominant_aroma_text(df_sub: pd.DataFrame) -> str:
    vals = []
    for col in ["aroma_primary", "aroma_secondary"]:
        if col in df_sub.columns:
            vals.extend([x for x in df_sub[col].fillna("").astype(str).tolist() if x.strip()])
    if not vals:
        return ""
    s = pd.Series(vals)
    return str(s.value_counts().index[0])


def plot_top_features(df_contrib_meta: pd.DataFrame, outdir: str, topn: int, value_col: str = "mean_abs_contribution"):
    clusters = sorted(df_contrib_meta["cluster"].unique().tolist())
    n = len(clusters)
    fig, axes = plt.subplots(1, n, figsize=(6*n, max(6, 0.28*topn + 2)), sharex=False)
    if n == 1:
        axes = [axes]
    for ax, k in zip(axes, clusters):
        sub = df_contrib_meta[df_contrib_meta["cluster"] == k].sort_values(value_col, ascending=False).head(topn).iloc[::-1]
        ax.barh(sub["feature"], sub[value_col])
        ax.set_title(f"Cluster {k}")
        ax.set_xlabel(value_col)
    fig.suptitle(f"Top {topn} features by cluster ({value_col})")
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, f"top{topn}_{value_col}_by_cluster.png"), dpi=160)
    plt.close(fig)


def plot_structure_subplots(df_struct: pd.DataFrame, df_top_meta: pd.DataFrame, outdir: str, value_col: str, title_suffix: str):
    cats = sorted(df_struct["structure_category"].fillna("unknown").astype(str).unique().tolist())
    clusters = sorted(df_struct["cluster"].unique().tolist())
    n = len(clusters)
    fig, axes = plt.subplots(1, n, figsize=(7*n, 5.8), sharey=True)
    if n == 1:
        axes = [axes]
    for ax, k in zip(axes, clusters):
        sub = df_struct[df_struct["cluster"] == k].copy()
        y = []
        ann = []
        for c in cats:
            part = sub[sub["structure_category"] == c]
            v = float(part["value_sum"].iloc[0]) if len(part) else 0.0
            y.append(v)
            src = df_top_meta[(df_top_meta["cluster"] == k) & (df_top_meta["structure_category"].fillna("unknown") == c)]
            ann.append(dominant_aroma_text(src))
        bars = ax.bar(cats, y)
        ax.set_title(f"Cluster {k}")
        ax.set_xticks(range(len(cats)))
        ax.set_xticklabels(cats, rotation=45, ha="right")
        ax.set_ylabel(value_col)
        for b, txt in zip(bars, ann):
            if txt:
                ax.text(b.get_x() + b.get_width()/2, b.get_height(), txt, rotation=90,
                        ha="center", va="bottom", fontsize=8)
    fig.suptitle(f"Structure-category distribution by cluster\n(annotation = dominant aroma_primary/aroma_secondary among top features) {title_suffix}")
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, f"structure_category_{value_col}_subplots.png"), dpi=160)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--effective_csv", default="effective_feature_toy_inputdep.csv")
    ap.add_argument("--compound_meta_csv",  default="../compound_flavor_profile/vcf_compounds_pubchem_structure_aroma_enriched.csv")
    ap.add_argument("--output_dir", default="class_contribution")
    ap.add_argument("--topn_features", type=int, default=30)
    ap.add_argument("--state_dict_path", default="gate_mixture_toy_inputdep.pt", help="Optional PyTorch state_dict to infer classifier weights.")
    ap.add_argument("--weight_csv", default="", help="Optional weight CSV if state_dict is not available.")
    ap.add_argument("--use_raw_x_if_present", action="store_true", help="Use x*d gate for contribution when raw feature cols exist.")
    args = ap.parse_args()

    ensure_dir(args.output_dir)

    df_eff = read_csv_auto(args.effective_csv)
    df_meta = read_csv_auto(args.compound_meta_csv)

    cluster_ids, weight_cols, gate_map, feature_names, z_cols, raw_feature_cols = extract_layout(df_eff)

    # load weights
    if args.weight_csv:
        W, weight_source = load_weight_csv(args.weight_csv, feature_names, cluster_ids)
    elif args.state_dict_path:
        W, weight_source = infer_classifier_weights_from_state_dict(args.state_dict_path, feature_names, cluster_ids)
    else:
        raise ValueError("Provide either --state_dict_path or --weight_csv to compute contributions.")

    # Save inferred weights
    if W.shape[0] == 1:
        dfW = pd.DataFrame({"feature": feature_names, "weight": W[0]})
    else:
        d = {"feature": feature_names}
        for i, k in enumerate(cluster_ids):
            d[f"cluster{k}_weight"] = W[i]
        dfW = pd.DataFrame(d)
    dfW.to_csv(os.path.join(args.output_dir, "inferred_classifier_weights.csv"), index=False, encoding="utf-8-sig")

    # contributions
    contrib = compute_sample_contributions(
        df_eff=df_eff,
        cluster_ids=cluster_ids,
        feature_names=feature_names,
        W=W,
        use_raw_x_if_present=args.use_raw_x_if_present,
    )
    contrib_meta = add_compound_metadata(contrib, df_meta, feature_col="feature")
    contrib_meta.to_csv(os.path.join(args.output_dir, "cluster_feature_contributions_with_metadata.csv"), index=False, encoding="utf-8-sig")

    top_abs = contrib_meta[contrib_meta["rank_by_abs_contrib"] <= args.topn_features].copy()
    top_abs.to_csv(os.path.join(args.output_dir, f"cluster_top{args.topn_features}_abs_contributions.csv"), index=False, encoding="utf-8-sig")

    top_pos = contrib_meta[contrib_meta["rank_by_positive_contrib"] <= args.topn_features].copy()
    top_pos.to_csv(os.path.join(args.output_dir, f"cluster_top{args.topn_features}_positive_contributions.csv"), index=False, encoding="utf-8-sig")

    top_neg = contrib_meta[contrib_meta["rank_by_negative_contrib"] <= args.topn_features].copy()
    top_neg.to_csv(os.path.join(args.output_dir, f"cluster_top{args.topn_features}_negative_contributions.csv"), index=False, encoding="utf-8-sig")

    # structure summaries
    struct_abs = summarize_structure(top_abs, "mean_abs_contribution")
    struct_abs.to_csv(os.path.join(args.output_dir, f"cluster_structure_top{args.topn_features}_abs_contrib_summary.csv"), index=False, encoding="utf-8-sig")

    struct_pos = summarize_structure(top_pos, "positive_mass")
    struct_pos.to_csv(os.path.join(args.output_dir, f"cluster_structure_top{args.topn_features}_positive_contrib_summary.csv"), index=False, encoding="utf-8-sig")

    struct_neg = summarize_structure(top_neg, "negative_mass_abs")
    struct_neg.to_csv(os.path.join(args.output_dir, f"cluster_structure_top{args.topn_features}_negative_contrib_summary.csv"), index=False, encoding="utf-8-sig")

    # plots
    plot_top_features(contrib_meta, args.output_dir, args.topn_features, "mean_abs_contribution")
    plot_top_features(contrib_meta, args.output_dir, args.topn_features, "positive_mass")
    plot_top_features(contrib_meta, args.output_dir, args.topn_features, "negative_mass_abs")

    plot_structure_subplots(struct_abs, top_abs, args.output_dir, "mean_abs_contribution", "(absolute)")
    plot_structure_subplots(struct_pos, top_pos, args.output_dir, "positive_mass", "(positive)")
    plot_structure_subplots(struct_neg, top_neg, args.output_dir, "negative_mass_abs", "(negative)")

    # diagnostics
    diag = pd.DataFrame([{
        "n_clusters": len(cluster_ids),
        "n_features": len(feature_names),
        "has_raw_feature_columns": int(len(raw_feature_cols) == len(feature_names)),
        "weight_source": weight_source,
        "weight_shape": str(tuple(W.shape)),
    }])
    diag.to_csv(os.path.join(args.output_dir, "contribution_diagnostics.csv"), index=False, encoding="utf-8-sig")

    print("Done.")
    print("weight_source:", weight_source)
    print("Saved:", os.path.join(args.output_dir, "cluster_feature_contributions_with_metadata.csv"))


if __name__ == "__main__":
    main()
