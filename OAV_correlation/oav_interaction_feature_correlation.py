#!/usr/bin/env python3
from __future__ import annotations

import argparse
import itertools
import math
import os
from typing import List, Tuple

import numpy as np
import pandas as pd

ENCODING = 'utf-8-sig'
LABEL_COLS_BASE = [
    'recipe_id', 'title', 'tsukurepo_count', 'label_high', 'label_low', 'is_binary_target', 'y_binary'
]
REACTION_PREFIX = 'reaction__'


def safe_read_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(path, encoding=ENCODING)


def point_biserial_from_xy(x: np.ndarray, y: np.ndarray) -> float:
    # Pearson correlation between continuous x and binary y
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.size == 0 or y.size == 0:
        return np.nan
    if np.nanstd(x) == 0 or np.nanstd(y) == 0:
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])


def spearman_from_xy(x: np.ndarray, y: np.ndarray) -> float:
    x = pd.Series(x).rank(method='average').to_numpy(dtype=float)
    y = pd.Series(y).rank(method='average').to_numpy(dtype=float)
    return point_biserial_from_xy(x, y)


def get_oav_feature_cols(df: pd.DataFrame) -> List[str]:
    exclude = set(LABEL_COLS_BASE)
    return [
        c for c in df.columns
        if c not in exclude and not c.startswith(REACTION_PREFIX)
        and pd.api.types.is_numeric_dtype(df[c])
    ]


def choose_feature_pool(df: pd.DataFrame, feature_cols: List[str], topk: int | None, top_corr_csv: str | None) -> List[str]:
    if top_corr_csv:
        top_df = safe_read_csv(top_corr_csv)
        name_col = None
        for cand in ['compound_name', 'feature', 'oav_feature', 'column_name']:
            if cand in top_df.columns:
                name_col = cand
                break
        if name_col is None:
            raise ValueError('top_corr_csv must contain one of: compound_name, feature, oav_feature, column_name')
        feats = [c for c in top_df[name_col].astype(str).tolist() if c in feature_cols]
        if not feats:
            raise ValueError('No overlapping compounds found between top_corr_csv and input dataset.')
        return list(dict.fromkeys(feats))

    if topk is None or topk >= len(feature_cols):
        return feature_cols

    sums = df[feature_cols].apply(pd.to_numeric, errors='coerce').fillna(0.0).sum(axis=0)
    return sums.sort_values(ascending=False).head(topk).index.tolist()


def interaction_value(a: np.ndarray, b: np.ndarray, mode: str) -> np.ndarray:
    if mode == 'product':
        return a * b
    if mode == 'min':
        return np.minimum(a, b)
    if mode == 'sqrt_product':
        return np.sqrt(np.maximum(a, 0.0) * np.maximum(b, 0.0))
    if mode == 'co_presence':
        return ((a > 0) & (b > 0)).astype(float)
    raise ValueError(f'Unknown mode: {mode}')


def summarize_by_label(v: np.ndarray, y: np.ndarray) -> Tuple[float, float, float, float]:
    hi = v[y == 1]
    lo = v[y == 0]
    mean_hi = float(np.mean(hi)) if hi.size else np.nan
    mean_lo = float(np.mean(lo)) if lo.size else np.nan
    nz_hi = float(np.mean(hi > 0)) if hi.size else np.nan
    nz_lo = float(np.mean(lo > 0)) if lo.size else np.nan
    return mean_hi, mean_lo, nz_hi, nz_lo


def build_pair_table(df: pd.DataFrame, feature_pool: List[str], y: np.ndarray, mode: str,
                     min_nonzero_rate: float, min_abs_corr: float) -> pd.DataFrame:
    X = df[feature_pool].apply(pd.to_numeric, errors='coerce').fillna(0.0)
    rows = []
    n_total = math.comb(len(feature_pool), 2) if len(feature_pool) >= 2 else 0
    done = 0

    for c1, c2 in itertools.combinations(feature_pool, 2):
        done += 1
        a = X[c1].to_numpy(dtype=float)
        b = X[c2].to_numpy(dtype=float)
        inter = interaction_value(a, b, mode)
        nonzero_rate = float(np.mean(inter > 0))
        if nonzero_rate < min_nonzero_rate:
            continue

        r_pb = point_biserial_from_xy(inter, y)
        if np.isnan(r_pb) or abs(r_pb) < min_abs_corr:
            continue
        rho = spearman_from_xy(inter, y)
        mean_hi, mean_lo, nz_hi, nz_lo = summarize_by_label(inter, y)
        rows.append({
            'feature_1': c1,
            'feature_2': c2,
            'interaction_mode': mode,
            'pointbiserial_r_with_y_binary': r_pb,
            'abs_pointbiserial_r': abs(r_pb),
            'spearman_rho_with_y_binary': rho,
            'mean_interaction_high': mean_hi,
            'mean_interaction_low': mean_lo,
            'mean_diff_high_minus_low': mean_hi - mean_lo if not (np.isnan(mean_hi) or np.isnan(mean_lo)) else np.nan,
            'nonzero_rate_all': nonzero_rate,
            'nonzero_rate_high': nz_hi,
            'nonzero_rate_low': nz_lo,
        })

    out = pd.DataFrame(rows)
    if len(out):
        out = out.sort_values(['abs_pointbiserial_r', 'pointbiserial_r_with_y_binary'], ascending=[False, False]).reset_index(drop=True)
    return out


def add_structure_info(pair_df: pd.DataFrame, structure_df: pd.DataFrame) -> pd.DataFrame:
    s = structure_df.copy()
    s['compound_name'] = s['compound_name'].astype(str)
    keep = [c for c in ['compound_name', 'structure_category', 'structure_reason', 'aroma_primary', 'aroma_secondary'] if c in s.columns]
    s = s[keep].drop_duplicates('compound_name')

    left = s.add_suffix('_1').rename(columns={'compound_name_1': 'feature_1'})
    right = s.add_suffix('_2').rename(columns={'compound_name_2': 'feature_2'})
    out = pair_df.merge(left, on='feature_1', how='left').merge(right, on='feature_2', how='left')
    out['structure_pair'] = (
        out.get('structure_category_1', pd.Series([''] * len(out))).fillna('missing').astype(str)
        + ' x ' +
        out.get('structure_category_2', pd.Series([''] * len(out))).fillna('missing').astype(str)
    )
    return out


def summarize_structure_pairs(pair_df: pd.DataFrame, topk: int) -> pd.DataFrame:
    if pair_df.empty:
        return pd.DataFrame(columns=['structure_pair', 'n_pairs', 'mean_abs_pointbiserial_r', 'median_abs_pointbiserial_r', 'mean_pointbiserial_r'])

    top_df = pair_df.head(topk).copy() if topk > 0 else pair_df.copy()
    return (
        top_df.groupby('structure_pair', dropna=False)
        .agg(
            n_pairs=('structure_pair', 'size'),
            mean_abs_pointbiserial_r=('abs_pointbiserial_r', 'mean'),
            median_abs_pointbiserial_r=('abs_pointbiserial_r', 'median'),
            mean_pointbiserial_r=('pointbiserial_r_with_y_binary', 'mean'),
        )
        .reset_index()
        .sort_values(['mean_abs_pointbiserial_r', 'n_pairs'], ascending=[False, False])
        .reset_index(drop=True)
    )


def main() -> None:
    ap = argparse.ArgumentParser(description='Compute correlation between pairwise OAV interaction features and y_binary.')
    ap.add_argument('--input', default='../final_dataset/recipe_binary_classification_dataset_oav_filtered.csv')
    ap.add_argument('--structure_csv', default='../compound_flavor_profile/vcf_compounds_pubchem_structure_aroma_enriched.csv')
    ap.add_argument('--top_corr_csv', default='', help='Optional CSV of pre-ranked single compounds (e.g. top_corr.csv).')
    ap.add_argument('--topk_compounds', type=int, default=50, help='Use top-K OAV compounds by total OAV if top_corr_csv is not given.')
    ap.add_argument('--mode', choices=['product', 'min', 'sqrt_product', 'co_presence'], default='product')
    ap.add_argument('--min_nonzero_rate', type=float, default=0.01)
    ap.add_argument('--min_abs_corr', type=float, default=0.0)
    ap.add_argument('--topk_summary', type=int, default=200)
    ap.add_argument('--output', default='oav_interaction_feature_correlation.csv')
    ap.add_argument('--summary_output', default='oav_interaction_structure_pair_summary.csv')
    args = ap.parse_args()

    df = safe_read_csv(args.input)
    if 'y_binary' not in df.columns:
        raise ValueError('Input dataset must contain y_binary.')
    df = df[df['y_binary'].isin([0, 1])].copy()
    y = df['y_binary'].to_numpy(dtype=float)

    feature_cols = get_oav_feature_cols(df)
    feature_pool = choose_feature_pool(
        df=df,
        feature_cols=feature_cols,
        topk=args.topk_compounds,
        top_corr_csv=args.top_corr_csv if args.top_corr_csv else None,
    )
    if len(feature_pool) < 2:
        raise ValueError('Need at least 2 OAV features to compute interactions.')

    pair_df = build_pair_table(
        df=df,
        feature_pool=feature_pool,
        y=y,
        mode=args.mode,
        min_nonzero_rate=args.min_nonzero_rate,
        min_abs_corr=args.min_abs_corr,
    )

    structure_df = safe_read_csv(args.structure_csv)
    if 'compound_name' not in structure_df.columns:
        raise ValueError('structure_csv must contain compound_name.')
    pair_df = add_structure_info(pair_df, structure_df)
    summary_df = summarize_structure_pairs(pair_df, topk=args.topk_summary)

    pair_df.to_csv(args.output, index=False, encoding=ENCODING)
    summary_df.to_csv(args.summary_output, index=False, encoding=ENCODING)

    excel_path = os.path.splitext(args.summary_output)[0] + '.xlsx'
    with pd.ExcelWriter(excel_path) as writer:
        summary_df.to_excel(writer, sheet_name='structure_pair_summary', index=False)
        pair_df.head(args.topk_summary).to_excel(writer, sheet_name='top_interactions', index=False)
        pd.DataFrame({'selected_feature': feature_pool}).to_excel(writer, sheet_name='feature_pool', index=False)

    print('Done.')
    print(f'input_rows                  : {len(df)}')
    print(f'n_oav_features_total        : {len(feature_cols)}')
    print(f'n_oav_features_used         : {len(feature_pool)}')
    print(f'interaction_mode            : {args.mode}')
    print(f'n_pairs_retained            : {len(pair_df)}')
    print(f'output_csv                  : {args.output}')
    print(f'summary_csv                 : {args.summary_output}')
    print(f'summary_xlsx                : {excel_path}')
    if len(pair_df):
        print('\nTop 10 interactions by abs correlation:')
        cols = [
            'feature_1', 'feature_2', 'structure_pair',
            'pointbiserial_r_with_y_binary', 'abs_pointbiserial_r',
            'mean_diff_high_minus_low', 'nonzero_rate_all'
        ]
        print(pair_df[cols].head(10).to_string(index=False))


if __name__ == '__main__':
    main()
