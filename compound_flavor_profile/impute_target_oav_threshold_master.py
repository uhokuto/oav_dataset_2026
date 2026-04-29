#!/usr/bin/env python3
"""
Impute missing odor-threshold values in target_oav_threshold_master.csv
using the structure/aroma-enriched compound table.

Workflow:
    1) build_target_oav_threshold_master.py
    2) this script
    3) downstream OAV vector construction reads the imputed master file

Compatibility policy:
- Preserve the original threshold-master columns and semantics as much as possible.
- `unique_threshold_ug_per_L` remains the downstream-compatible FINAL threshold value.
- New explicit columns are added so observed / estimated / final values are easy to inspect.
"""

from __future__ import annotations

import argparse
import math
import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

ENCODING = "utf-8-sig"
GREEK_MAP = {
    "α": "alpha",
    "β": "beta",
    "γ": "gamma",
    "δ": "delta",
    "ε": "epsilon",
    "κ": "kappa",
    "ω": "omega",
}
STOPWORDS = {
    "acid", "ester", "ketone", "aldehyde", "alcohol", "oxide", "cis", "trans",
    "alpha", "beta", "gamma", "delta", "isomer", "methyl", "ethyl", "propyl",
    "butyl", "sec", "tert", "iso", "n",
}
CATEGORY_MIN_MEASURED = {
    "default": 3,
    "sulfur": 4,
}
TOPK_NEIGHBORS = 5


@dataclass
class Neighbor:
    compound_name: str
    threshold: float
    similarity: float


def normalize_text(s: object) -> str:
    if s is None:
        return ""
    s = str(s)
    for k, v in GREEK_MAP.items():
        s = s.replace(k, v)
    s = s.replace("μ", "u").replace("µ", "u")
    s = s.replace("–", "-").replace("—", "-").replace("−", "-")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def normalize_name_for_similarity(name: str) -> str:
    s = normalize_text(name).lower()
    s = s.replace("/", " ")
    s = s.replace("-", " ")
    s = re.sub(r"\([^)]*\)", " ", s)
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    s = re.sub(r"\b([re])\b", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def tokenize_name(name: str) -> List[str]:
    s = normalize_name_for_similarity(name)
    toks = [t for t in s.split() if t and t not in STOPWORDS and not t.isdigit()]
    return toks


def derive_name_root(name: str) -> str:
    toks = tokenize_name(name)
    if not toks:
        return ""
    toks = sorted(toks, key=len, reverse=True)
    return " ".join(toks[:3])


def extract_carbon_count(molecular_formula: object, compound_name: str = "") -> Optional[int]:
    formula = normalize_text(molecular_formula)
    if formula:
        m = re.search(r"C(\d+)", formula)
        if m:
            try:
                return int(m.group(1))
            except Exception:
                pass
    name = normalize_name_for_similarity(compound_name)
    stems = {
        "meth": 1, "eth": 2, "prop": 3, "but": 4, "pent": 5, "hex": 6,
        "hept": 7, "oct": 8, "non": 9, "dec": 10, "undec": 11, "dodec": 12,
        "tridec": 13, "tetradec": 14, "pentadec": 15,
    }
    for stem, n in sorted(stems.items(), key=lambda kv: -len(kv[0])):
        if stem in name:
            return n
    return None


def safe_float(x: object) -> Optional[float]:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return None
    try:
        v = float(x)
        if math.isnan(v) or v <= 0:
            return None
        return v
    except Exception:
        return None


def load_threshold_master(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, encoding=ENCODING)
    required = {
        "compound_name", "threshold_file_found", "selected_attr", "selected_rule",
        "n_used", "unique_threshold_ug_per_L", "threshold_master_found"
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"threshold master missing columns: {sorted(missing)}")
    df["compound_name"] = df["compound_name"].map(normalize_text)
    return df


def load_enriched(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, encoding=ENCODING)
    required = {"compound_name", "structure_category", "molecular_formula", "aroma_primary", "aroma_secondary"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"enriched table missing columns: {sorted(missing)}")

    df["compound_name"] = df["compound_name"].map(normalize_text)

    keep_cols = [
        "compound_name", "structure_category", "structure_reason", "aroma_primary", "aroma_secondary",
        "aroma_tags", "pubchem_cid", "pubchem_title", "iupac_name", "molecular_formula",
        "canonical_smiles", "isomeric_smiles", "match_confidence", "resolution_status"
    ]
    keep_cols = [c for c in keep_cols if c in df.columns]

    sort_cols = [c for c in ["match_confidence", "resolution_status"] if c in df.columns]
    if sort_cols:
        df = df[keep_cols].sort_values(sort_cols, ascending=True, kind="mergesort")
    else:
        df = df[keep_cols].copy()
    df = df.drop_duplicates(subset=["compound_name"], keep="first").reset_index(drop=True)

    df["structure_category"] = df["structure_category"].fillna("")
    df["name_norm"] = df["compound_name"].map(normalize_name_for_similarity)
    df["name_root"] = df["compound_name"].map(derive_name_root)
    df["carbon_count"] = [extract_carbon_count(f, n) for f, n in zip(df.get("molecular_formula", ""), df["compound_name"])]
    return df


def string_similarity(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    return SequenceMatcher(None, a, b).ratio()


def jaccard_similarity(a_tokens: List[str], b_tokens: List[str]) -> float:
    a, b = set(a_tokens), set(b_tokens)
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def carbon_similarity(c1: Optional[int], c2: Optional[int]) -> float:
    if c1 is None or c2 is None:
        return 0.45
    diff = abs(c1 - c2)
    return math.exp(-diff / 2.5)


def compute_similarity(target: pd.Series, candidate: pd.Series) -> float:
    seq = string_similarity(target["name_norm"], candidate["name_norm"])
    jac = jaccard_similarity(tokenize_name(target["compound_name"]), tokenize_name(candidate["compound_name"]))
    carb = carbon_similarity(target.get("carbon_count"), candidate.get("carbon_count"))

    root_bonus = 0.0
    if target.get("name_root") and target.get("name_root") == candidate.get("name_root"):
        root_bonus += 0.20
    elif target.get("name_root") and candidate.get("name_root"):
        if target["name_root"].split()[:1] == candidate["name_root"].split()[:1]:
            root_bonus += 0.10

    aroma_bonus = 0.0
    if normalize_text(target.get("aroma_primary", "")) and normalize_text(target.get("aroma_primary", "")) == normalize_text(candidate.get("aroma_primary", "")):
        aroma_bonus += 0.05

    sim = 0.55 * seq + 0.25 * jac + 0.20 * carb + root_bonus + aroma_bonus
    return max(0.0, min(sim, 1.5))


def weighted_log_mean(values: List[float], weights: List[float]) -> float:
    vals = np.asarray(values, dtype=float)
    ws = np.asarray(weights, dtype=float)
    ws = np.maximum(ws, 1e-6)
    return float(np.exp(np.sum(ws * np.log(vals)) / np.sum(ws)))


def build_category_pools(measured_df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    pools: Dict[str, pd.DataFrame] = {}
    for cat, sub in measured_df.groupby("structure_category", dropna=False):
        if not cat or cat == "other":
            continue
        pools[cat] = sub.copy().reset_index(drop=True)
    return pools


def summarize_neighbors(neighbors: List[Neighbor]) -> Tuple[str, str, str]:
    if not neighbors:
        return "", "", ""
    names = " | ".join(n.compound_name for n in neighbors)
    values = " | ".join(f"{n.threshold:.6g}" for n in neighbors)
    sims = " | ".join(f"{n.similarity:.3f}" for n in neighbors)
    return names, values, sims


def impute_one(target: pd.Series, pool: pd.DataFrame) -> Tuple[Optional[float], str, int, List[Neighbor], str]:
    if pool.empty:
        return None, "no_candidates_in_category", 0, [], "none"

    rows: List[Neighbor] = []
    for _, cand in pool.iterrows():
        thr = safe_float(cand.get("unique_threshold_ug_per_L_original"))
        if thr is None:
            continue
        sim = compute_similarity(target, cand)
        rows.append(Neighbor(compound_name=cand["compound_name"], threshold=thr, similarity=sim))

    if not rows:
        return None, "no_valid_threshold_candidates", 0, [], "none"

    rows.sort(key=lambda x: (-x.similarity, x.compound_name))
    top = rows[:TOPK_NEIGHBORS]
    min_required = CATEGORY_MIN_MEASURED.get(target["structure_category"], CATEGORY_MIN_MEASURED["default"])

    if len(top) >= min_required:
        vals = [n.threshold for n in top]
        weights = [max(n.similarity, 0.05) ** 2 for n in top]
        est = weighted_log_mean(vals, weights)
        mean_sim = float(np.mean([n.similarity for n in top]))
        conf = "high" if mean_sim >= 0.78 else "medium" if mean_sim >= 0.58 else "low"
        if target["structure_category"] == "sulfur" and conf == "high":
            conf = "medium"
        return est, "imputed_weighted_log_mean_same_category", len(top), top, conf

    measured_vals = [safe_float(x) for x in pool["unique_threshold_ug_per_L_original"].tolist()]
    measured_vals = [x for x in measured_vals if x is not None]
    if len(measured_vals) >= min_required:
        est = float(np.median(measured_vals))
        conf = "medium" if target["structure_category"] != "sulfur" else "low"
        return est, "imputed_category_median", len(measured_vals), [], conf

    return None, "insufficient_measured_compounds_in_category", len(measured_vals), [], "none"


def main() -> None:
    

    parser = argparse.ArgumentParser(description="Impute missing thresholds using structure/aroma categories.")
    parser.add_argument("--threshold_master", default="../compound_scraping/vcf_threshold_master_tables/target_oav_threshold_master.csv")
    parser.add_argument("--enriched", default="vcf_compounds_pubchem_structure_aroma_enriched.csv")
    parser.add_argument("--output", default="target_oav_threshold_master_imputed.csv")
    parser.add_argument("--summary_output", default="target_oav_threshold_imputation_summary.csv")
    args = parser.parse_args()



    th = load_threshold_master(args.threshold_master)
    en = load_enriched(args.enriched)

    merged = th.merge(en, on="compound_name", how="left")
    merged["threshold_original_ug_per_L"] = merged["unique_threshold_ug_per_L"]
    merged["original_threshold_master_found"] = merged["threshold_master_found"].fillna(0).astype(int)
    merged["is_other_structure"] = (merged["structure_category"].fillna("") == "other").astype(int)
    merged["has_structure_category"] = merged["structure_category"].fillna("").ne("").astype(int)

    measured_pool = merged[
        (merged["original_threshold_master_found"] == 1)
        & merged["structure_category"].fillna("").ne("")
        & (merged["structure_category"] != "other")
    ].copy()
    measured_pool["unique_threshold_ug_per_L_original"] = measured_pool["threshold_original_ug_per_L"]
    category_pools = build_category_pools(measured_pool)

    extra_rows = []
    for _, row in merged.iterrows():
        original_threshold = safe_float(row.get("threshold_original_ug_per_L"))
        original_found = int(row.get("original_threshold_master_found", 0))
        final_threshold = original_threshold
        final_found = 1 if original_threshold is not None and original_found == 1 else 0
        final_source = "observed_vcf" if final_found == 1 else ""

        # Preserve original threshold-master metadata unless we truly need an imputation method.
        selected_attr = row.get("selected_attr", "")
        selected_rule = row.get("selected_rule", "")
        n_used = row.get("n_used", np.nan)

        imputed_threshold = np.nan
        imputed_flag = 0
        imputation_method = ""
        imputation_confidence = ""
        imputation_structure_category = ""
        neighbor_names = ""
        neighbor_thresholds = ""
        neighbor_similarities = ""

        structure_category = normalize_text(row.get("structure_category", ""))

        if final_found != 1:
            if not structure_category:
                final_source = "missing_no_structure"
            elif structure_category == "other":
                final_source = "missing_other_excluded"
            else:
                pool = category_pools.get(structure_category, pd.DataFrame())
                est, rule, used, neighbors, conf = impute_one(row, pool)
                if est is not None:
                    imputed_threshold = est
                    final_threshold = est
                    final_found = 1
                    final_source = "imputed_from_similar" if "weighted" in rule else "imputed_from_category"
                    imputed_flag = 1
                    imputation_method = rule
                    imputation_confidence = conf
                    imputation_structure_category = structure_category
                    n_used = used
                    neighbor_names, neighbor_thresholds, neighbor_similarities = summarize_neighbors(neighbors)
                else:
                    final_found = 0
                    final_source = "missing_nonother_not_imputed"
                    imputed_flag = 0
                    imputation_method = rule
                    imputation_confidence = conf
                    imputation_structure_category = structure_category
                    n_used = used
                    neighbor_names, neighbor_thresholds, neighbor_similarities = summarize_neighbors(neighbors)

        extra_rows.append({
            "compound_name": row["compound_name"],
            "selected_attr": selected_attr,
            "selected_rule": selected_rule,
            "n_used": n_used,
            "unique_threshold_ug_per_L": final_threshold,
            "threshold_master_found": final_found,
            "threshold_estimated_ug_per_L": imputed_threshold,
            "threshold_final_ug_per_L": final_threshold,
            "threshold_value_source": final_source,
            "threshold_final_source": final_source,
            "threshold_imputed_flag": imputed_flag,
            "threshold_imputation_method": imputation_method,
            "threshold_imputation_confidence": imputation_confidence,
            "imputation_structure_category": imputation_structure_category,
            "threshold_neighbor_compounds": neighbor_names,
            "threshold_neighbor_values_ug_per_L": neighbor_thresholds,
            "threshold_neighbor_similarities": neighbor_similarities,
        })

    extra_df = pd.DataFrame(extra_rows)

    out = merged.drop(columns=[
        "unique_threshold_ug_per_L", "threshold_master_found", "selected_attr", "selected_rule", "n_used"
    ]).merge(extra_df, on="compound_name", how="left")

    front_cols = [
        "compound_name", "threshold_file_found", "selected_attr", "selected_rule", "n_used",
        "unique_threshold_ug_per_L", "threshold_master_found"
    ]
    explicit_cols = [
        "threshold_original_ug_per_L", "threshold_estimated_ug_per_L", "threshold_final_ug_per_L",
        "threshold_value_source", "threshold_final_source", "threshold_imputed_flag",
        "threshold_imputation_method", "threshold_imputation_confidence", "imputation_structure_category"
    ]
    remaining = [c for c in out.columns if c not in front_cols + explicit_cols]
    out = out[front_cols + explicit_cols + remaining]
    out.to_csv(args.output, index=False, encoding=ENCODING)

    total = len(out)
    observed = int((out["threshold_value_source"] == "observed_vcf").sum())
    imputed = int(out["threshold_imputed_flag"].fillna(0).astype(int).sum())
    final_found = int(out["threshold_master_found"].fillna(0).astype(int).sum())
    excluded_other = int((out["threshold_value_source"] == "missing_other_excluded").sum())
    no_structure = int((out["threshold_value_source"] == "missing_no_structure").sum())
    nonother_not_imputed = int((out["threshold_value_source"] == "missing_nonother_not_imputed").sum())

    summary = pd.DataFrame([{
        "n_total_compounds": total,
        "n_observed_vcf": observed,
        "observed_rate": observed / total if total else 0.0,
        "n_imputed": imputed,
        "imputed_rate": imputed / total if total else 0.0,
        "n_final_found": final_found,
        "final_found_rate": final_found / total if total else 0.0,
        "n_missing_other_excluded": excluded_other,
        "n_missing_no_structure": no_structure,
        "n_missing_nonother_not_imputed": nonother_not_imputed,
    }])

    by_source = out["threshold_value_source"].fillna("missing_unknown").value_counts().rename_axis("threshold_value_source").reset_index(name="count")
    by_source["rate"] = by_source["count"] / total if total else 0.0
    by_cat = out.groupby(["structure_category", "threshold_value_source"], dropna=False).size().reset_index(name="count")

    summary.to_csv(args.summary_output, index=False, encoding=ENCODING)
    with pd.ExcelWriter(args.summary_output.replace('.csv', '.xlsx')) as writer:
        summary.to_excel(writer, sheet_name="summary", index=False)
        by_source.to_excel(writer, sheet_name="by_source", index=False)
        by_cat.to_excel(writer, sheet_name="by_structure_and_source", index=False)

    print("Done.")
    print(f"output       : {args.output}")
    print(f"summary csv  : {args.summary_output}")
    print(f"summary xlsx : {args.summary_output.replace('.csv', '.xlsx')}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
