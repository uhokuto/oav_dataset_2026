
# Molecule source decomposition for MOE cluster interpretation

This script links:
- cluster assignments / q-weights / top molecules
- ingredient amount tables
- ingredient→compound composition tables

and computes, for each cluster and top molecule:

    source_mass(cluster, ingredient, molecule)
      = mean_amount_weighted_by_q(cluster, ingredient) * mg_per_g(ingredient, molecule)

Then it normalizes across ingredients to get:

    source_ratio = source_mass / sum_ingredients(source_mass)

## Inputs

- `--effective_csv`
  - `effective_feature_toy_inputdep.csv`
  - must contain `recipe_id`, `cluster{k}_w`, and `*_z`
- `--grams_csv`
  - ingredient-amount wide table by `recipe_id`
- `--ingredient_compound_csv`
  - long table with columns:
    - `canonical`
    - `compound_name`
    - `mg_per_g`
- `--top_features_csv` (optional)
  - if supplied, should contain at least:
    - `cluster`
    - `feature`
  - and preferably one of:
    - `effective_z_mean`
    - `gate_mean_weighted_by_q`
    - `mean_abs_contribution`
    - `positive_mass`

If `--top_features_csv` is omitted, the script selects top molecules by
cluster-weighted `effective_z_mean`.

## Example

```bash
python analyze_molecule_sources.py \
  --effective_csv /mnt/data/effective_feature_toy_inputdep.csv \
  --grams_csv /mnt/data/recipe_grams_whitelist_composition_labeled_wide.csv \
  --ingredient_compound_csv /mnt/data/vcf_ingredient_compounds_long.csv \
  --output_dir /mnt/data/molecule_source_outputs \
  --topn_molecules 30 \
  --topn_ingredients 15 \
  --topn_ingredients_per_molecule 5
```

## Outputs

- `cluster_ingredient_mean_weighted.csv`
- `cluster_top_molecules_for_source.csv`
- `cluster_top_molecule_source_composition.csv`
- `cluster{k}_top15_ingredients.png`
- `cluster{k}_top30_molecule_source_stacks.png`
- `cluster{k}_top30_molecule_source_mass_stacks.png`
