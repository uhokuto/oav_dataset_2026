
# OAV / 分量 相関比較パッケージ

このスクリプトは、つくれぽ知覚語彙から 2 値ラベルを作り、
以下の4種類の特徴量とラベルの相関を計算します。

- 素材分量ベース (`grams`)
- 分子濃度ベース (`Cprime`)
- OAV
- log1p(OAV)

さらに、絶対相関上位 Top-N の reduced dataset を書き出します。

## 追加した知覚語彙
旧版に対して、次の語を追加または補助扱いにしました。

### egg_rich 側で追加
- 焼きプリン
- 蒸しプリン
- 昔ながら
- 固め
- 硬め
- しっかり
- もっちり
- ずっしり
- ねっとり
- もったり
- カスタードプリン

### milky 側で追加
- 牛乳プリン
- パンナコッタ
- パンナコッタみたい
- なめらか
- ふるふる
- ふわとろ
- とろける
- やわらか
- 柔らか
- ぷるぷる

### neutral として残した語
- とろ
- とろとろ

`toro` 系は非常に頻出で曖昧なので、今回はラベル決定には直接使っていません。

## 実行例
```bash
python build_recipe_oav_features_with_composition_labels_corr.py \
  --recipes_csv /mnt/data/recipes_one_row_per_recipe.csv \
  --grams_csv /mnt/data/pudding_amounts_bow_whitelist_only_white_ratio_ge_08_best_effort.csv \
  --numeric_compounds_csv /mnt/data/vcf_ingredient_compounds_numeric_only.csv \
  --oav_master_csv /mnt/data/target_oav_threshold_master.csv \
  --output_dir /mnt/data/corr_outputs \
  --hard_margin 1 \
  --min_total_score 1 \
  --topn_list 10,20,50,100
```

## 主な出力
- `recipe_tsukurepo_composition_labels_binary_only.csv`
- `corr_grams_vs_label.csv`
- `corr_oav_vs_label.csv`
- `corr_log1p_oav_vs_label.csv`
- `corr_cprime_vs_label.csv`
- `recipe_oav_top20_by_abs_corr.csv` など

## 注意
この相関は全データに対して計算する exploratory 用です。
論文本番の Top-N feature selection は、**CV の train fold 内だけで**相関を計算してください。
