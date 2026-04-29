
import pandas as pd
import re
from pathlib import Path
import unicodedata

INPUT_RECIPE = Path('../data_from_mongo_ner/recipes_one_row_per_recipe.csv')
OUTDIR = Path('.')
CANONICAL_MASTER_CSV = Path('../normalize_ingredname/canonical_master.csv')


def normalize_text(s: str) -> str:
    if pd.isna(s):
        return ''
    s = str(s).replace('\u3000', ' ')
    s = re.sub(r'\s+', ' ', s)
    return s.strip()


def hira_to_kata(s: str) -> str:
    out = []
    for ch in s:
        code = ord(ch)
        if 0x3041 <= code <= 0x3096:
            out.append(chr(code + 0x60))
        else:
            out.append(ch)
    return ''.join(out)


def normalize_surface(s: str) -> str:
    s = unicodedata.normalize('NFKC', str(s)).replace('\u3000', ' ').strip()
    s = hira_to_kata(s)
    s = re.sub(r'\s+', '', s)
    return s


def contains_any(text: str, patterns: list[str]) -> bool:
    return any(p in text for p in patterns)


def load_blacklist_terms_from_master(path: Path) -> list[str]:
    if not path.exists():
        raise FileNotFoundError(f'canonical master not found: {path}')
    df = pd.read_csv(path)
    required = {'blacklist_flag', 'canonical_name'}
    if not required.issubset(df.columns):
        raise ValueError('canonical_master.csv must contain blacklist_flag and canonical_name')

    terms: set[str] = set()
    bl = df[df['blacklist_flag'].fillna(0).astype(int) == 1].copy()
    for _, row in bl.iterrows():
        canonical = str(row.get('canonical_name', '')).strip()
        if canonical:
            terms.add(canonical)
            terms.add(normalize_surface(canonical))
        for col in ['raw_variants', 'normalized_variant_keys']:
            if col not in bl.columns:
                continue
            val = row.get(col, '')
            if pd.isna(val) or str(val).strip() == '':
                continue
            if col == 'raw_variants':
                # raw_variants is like "塩(48) | 塩胡椒(4)"
                parts = [re.sub(r'\(\d+\)$', '', p.strip()) for p in str(val).split('|') if p.strip()]
                for p in parts:
                    if p:
                        terms.add(p)
                        terms.add(normalize_surface(p))
            else:
                for p in [p.strip() for p in str(val).split('|') if p.strip()]:
                    terms.add(p)
    return sorted(terms, key=lambda x: (-len(x), x))


CORE_INGREDIENTS = {
    'egg': ['卵', 'たまご', '玉子', '卵黄', '卵白'],
    'milk': ['牛乳', '豆乳', '低脂肪乳', '無脂肪乳', '生乳', '練乳', 'スキムミルク'],
    'sugar': ['砂糖', '上白糖', 'グラニュー糖', '三温糖', 'てんさい糖', '黒糖', '黒蜜', 'はちみつ', 'メープル'],
    'gelling': ['ゼラチン', '寒天', 'アガー', 'ゼライス', 'クックゼラチン'],
}
PROCESS_PATTERNS = {
    'steam': ['蒸す', '蒸し', '蒸し器', '蒸し焼き'],
    'bake': ['焼く', '焼き', 'オーブン', 'トースト', 'ベイク'],
    'bain_marie': ['湯せん', '湯煎'],
    'chill': ['冷やす', '冷蔵', '冷凍', '冷まして', '固める'],
    'mix': ['混ぜる', '混ぜ', 'かき混ぜ', '泡立て', '泡立てる'],
    'heat': ['火にかけ', '加熱', '温め', '煮', '沸騰'],
    'strain': ['こす', '漉す', '裏ごし'],
    'dissolve': ['溶かす', 'ふやかす'],
}
SOFT_HYBRID_INGREDIENTS = list(set(['パン', 'ロールパン', 'フランスパン', 'バゲット', 'スポンジ', 'カステラ', 'ビスケット', 'クッキー', '切り餅', '餅', 'ご飯', 'うどん', 'パスタ', 'パイ', 'ケーキ', 'トースト']))
TITLE_HYBRID_PATTERNS = ['パン', 'タルト', 'パイ', 'ケーキ', 'トースト', 'サンド']
TITLE_EXCEPTIONS = ['プリンケーキ']

HARD_BLACKLIST_INGREDIENTS = load_blacklist_terms_from_master(CANONICAL_MASTER_CSV)

recipes = pd.read_csv(INPUT_RECIPE).fillna('')
for col in ['title', 'summary', 'ingredients_combined', 'steps_combined']:
    recipes[col] = recipes[col].map(normalize_text)
recipes['title_norm'] = recipes['title'].map(normalize_surface)
recipes['ingredients_norm'] = recipes['ingredients_combined'].map(normalize_surface)


def extract_recipe_features(row: pd.Series) -> pd.Series:
    text_ing = row['ingredients_combined']
    text_steps = row['steps_combined']
    title = row['title']
    ing_norm = row['ingredients_norm']
    title_norm = row['title_norm']

    has_egg = contains_any(text_ing, CORE_INGREDIENTS['egg'])
    has_milk = contains_any(text_ing, CORE_INGREDIENTS['milk'])
    has_sugar = contains_any(text_ing, CORE_INGREDIENTS['sugar'])
    has_gelling = contains_any(text_ing, CORE_INGREDIENTS['gelling'])
    proc = {name: contains_any(text_steps, pats) for name, pats in PROCESS_PATTERNS.items()}

    hard_hits = []
    for p in HARD_BLACKLIST_INGREDIENTS:
        if p in text_ing or p in title or p in ing_norm or p in title_norm:
            hard_hits.append(p)
    hard_hits = sorted(set(hard_hits), key=lambda x: (-len(x), x))

    soft_hits = [p for p in SOFT_HYBRID_INGREDIENTS if p in text_ing or p in title]
    title_hybrid = [p for p in TITLE_HYBRID_PATTERNS if p in title and p not in TITLE_EXCEPTIONS]

    is_blacklist = int(len(hard_hits) > 0)
    is_hybrid = int((len(soft_hits) > 0) or (len(title_hybrid) > 0))

    score = 0
    if has_egg: score += 3
    if has_milk: score += 3
    if has_sugar: score += 2
    if proc['steam']: score += 3
    if proc['bake']: score += 2
    if proc['bain_marie']: score += 2
    if proc['chill']: score += 2
    if has_gelling: score += 2
    if proc['mix']: score += 1
    if proc['heat']: score += 1
    if proc['strain']: score += 1
    if proc['dissolve']: score += 1
    score -= 5 * len(hard_hits)
    score -= 2 * len(soft_hits)
    score -= 2 * len(title_hybrid)

    structural_process = proc['steam'] or proc['bake'] or proc['bain_marie'] or proc['chill']
    base_core = (has_egg and has_milk and structural_process) or (has_milk and has_gelling and proc['chill'])
    is_pudding_core = int(base_core and not is_blacklist)

    if is_blacklist:
        recipe_type = 'blacklist_non_pudding'
    elif is_pudding_core and is_hybrid:
        recipe_type = 'hybrid_pudding'
    elif is_pudding_core:
        recipe_type = 'core_pudding'
    elif is_hybrid:
        recipe_type = 'hybrid_noncore'
    else:
        recipe_type = 'other_pudding_like'

    return pd.Series({
        'has_egg': int(has_egg), 'has_milk': int(has_milk), 'has_sugar': int(has_sugar), 'has_gelling': int(has_gelling),
        'proc_steam': int(proc['steam']), 'proc_bake': int(proc['bake']), 'proc_bain_marie': int(proc['bain_marie']), 'proc_chill': int(proc['chill']),
        'proc_mix': int(proc['mix']), 'proc_heat': int(proc['heat']), 'proc_strain': int(proc['strain']), 'proc_dissolve': int(proc['dissolve']),
        'blacklist_hits': ' | '.join(hard_hits), 'hybrid_hits': ' | '.join(soft_hits + title_hybrid),
        'is_blacklist': is_blacklist, 'is_hybrid': is_hybrid, 'is_pudding_core': is_pudding_core,
        'pudding_score': score, 'recipe_type': recipe_type,
    })

feat = recipes.apply(extract_recipe_features, axis=1)
out = pd.concat([recipes, feat], axis=1)
out['analysis_keep'] = ((out['is_pudding_core'] == 1) & (out['is_blacklist'] == 0)).astype(int)
out['analysis_bucket'] = out['recipe_type']

cols_order = [
    'recipe_id', 'title', 'tsukurepo_count', 'recipe_type', 'analysis_bucket', 'analysis_keep',
    'is_pudding_core', 'is_blacklist', 'is_hybrid', 'pudding_score',
    'blacklist_hits', 'hybrid_hits',
    'has_egg', 'has_milk', 'has_sugar', 'has_gelling',
    'proc_steam', 'proc_bake', 'proc_bain_marie', 'proc_chill', 'proc_mix', 'proc_heat', 'proc_strain', 'proc_dissolve',
    'ingredients_combined', 'steps_combined'
]
out = out[cols_order]
out.to_csv(OUTDIR / 'pudding_recipe_filter_flags.csv', index=False, encoding='utf-8-sig')
summary = out.groupby('recipe_type').agg(recipes=('recipe_id', 'count'), mean_score=('pudding_score', 'mean'), median_tsukurepo=('tsukurepo_count', 'median')).reset_index().sort_values(['recipes', 'mean_score'], ascending=[False, False])
summary.to_csv(OUTDIR / 'pudding_recipe_type_summary.csv', index=False, encoding='utf-8-sig')
keep = out[out['analysis_keep'] == 1].copy().sort_values(['pudding_score', 'tsukurepo_count'], ascending=[False, False])
keep.to_csv(OUTDIR / 'pudding_core_recipes.csv', index=False, encoding='utf-8-sig')
black = out[out['is_blacklist'] == 1].copy().sort_values(['tsukurepo_count', 'pudding_score'], ascending=[False, True])
black.to_csv(OUTDIR / 'pudding_blacklist_recipes.csv', index=False, encoding='utf-8-sig')
hyb = out[(out['is_hybrid'] == 1) & (out['is_blacklist'] == 0)].copy().sort_values(['tsukurepo_count', 'pudding_score'], ascending=[False, False])
hyb.to_csv(OUTDIR / 'pudding_hybrid_recipes.csv', index=False, encoding='utf-8-sig')
