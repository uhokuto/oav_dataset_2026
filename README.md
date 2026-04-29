
---

# フォルダ：/data_from_mongo_ner

---



# 0. Cookpad レシピの正規化・フィルタ・分量正規化


mongoDBからキーワードで対象レシピを抽出(つくれぽも抽出する)

-  `/data_from_mongo/recipe_tukurepo_from_mongo.py`

**出力ファイル**
-  `/data_from_mongo/recipes_{keywords[0]}.json`
- `/data_from_mongo/recipes_one_row_per_recipe.csv`


上記データの素材名をspacyでざっくり固有表現変換

-  `/data_from_mongo_ner/detect_ingred_ner_spacy.py`

**書き出しファイル**
-  `/data_from_mongo/ners{}.csv`
-  `/data_from_mongo/ners{}.pickle`

**処理概要**
大雑把な正規化素材名(nanonical)を検出するが、本格的には、いかのpudding_normalize.py
で、このcanonicalとcookpad表記名の両者を参照して精密に正規化する。
なお、水は、spacyで食品固有表現に入らないため、ハードコーディングで水、お湯は水かつ
固有表現ラベル'water'とする。

---

# フォルダ：/プリンデータセット/normalize_ingredname

---



## 0-1. 素材名正規化辞書の作成

**目的**
- Cookpad の表記揺れ素材名を canonical 素材名に統一する。つまりsynonymもこのプログラムで一気に統一語彙に集約する
- 各語彙は、もとになったcookpad素材表記とspacy表記を併記。前者は後続プログラムでcanonicalに変換するための参照データ
- 各語彙に後続での処理対象か否かについて以下のフラグをもつ

1) core_flag：コア素材か
2) extended_flag：エクステンド素材か　ホワイトリスト対象になる
3) blacklist_flag：除外対象レシピに含まれる素材か　ホワイトリスト対象になる
4) oav_direct_flag：OAV値計算対象か
5) reaction_flag：調理工程特徴処理において化学反応に影響があるか（メイラードなど）
6) heat_coagulation_flag：調理工程で加熱すると凝固する（香りを阻害）か
7) cooling_gel_flag：冷却によってゲル化により香りを阻害するか


**プログラム**

-   `normalize_ingredname/pudding_normalize_seed.py`

**処理概要**
ハードコーディングで、CORE素材、EXTEND素材が書かれているがこれは、上記のフラグを立てる対象を決めるため。

**主な入力**
 bertによる類似語彙は採用せず、spacy固有表現(ner_name)とcookpadの素材表記(origin_name)
 だけを使う



**主な出力**

-   canonical master.csv 
-   canonical master seed.csv



## 重要：手補正の対象ファイル
canonical master.csv この一覧を見て下記のフラグを必要に応じて更新（件数が多いものだけで良い）
後続のレシピのフィルタリング、正規化素材名、分量によるデータセット作成、OAVの計算、調理工程特徴
など多くのプログラムがこれを参照するので要注意
1) core_flag：コア素材か

2) extended_flag：エクステンド素材か　ホワイトリスト対象になる

3) blacklist_flag：除外対象レシピに含まれる素材か　ホワイトリスト対象になる

4) oav_direct_flag：OAV値計算対象か

5) reaction_flag：調理工程特徴処理において化学反応に影響があるか（メイラードなど）

6) heat_coagulation_flag：調理工程で加熱すると凝固する（香りを阻害）か

7) cooling_gel_flag：冷却によってゲル化により香りを阻害するか

---

# フォルダ：/プリンデータセット/recipe_filter

---

## 0-2. プリン core レシピの抽出

**目的**
- /normalize_ingredname/canonical_master.csvのブラックリストフラグにもとづき実態としてプリンでないレシピを除外する。
　（ブラックリストフラグがある素材が１つでもあるレシピは除外）


**プログラム**

-   `/recipe_filter/pudding_recipe_filter_master.py`

**主な入力**

-   cooipad元レシピ CSV
-   canonical_master.csv

**主な出力**

-   `pudding_core_recipes.csv`



---

# フォルダ：/プリンデータセット/normalized_ingred_dataset

---

## 0-3. 分量正規化

**目的**
上記でブラックリストフィルタしたレシピデータを final canonical 素材ごとのグラムに換算した結果を書き出す。なお、グラム換算対象は、canonical_master.csvで、CORE, か、EXTENDフラグ（つまり
ホワイトリスト）が１のものに限定する。’分の１’など特殊な表記も変換する。また、素材毎の比重を加味
して体積表示の分量もグラム換算する。
   
#### この時点で「使う素材」「使わない素材」が確定します。

**プログラム**

-   `/normalized_ingred_dataset/pudding_amount_normalize_master.py`

**主な入力**

-   `pudding_core_recipes.csv`
-   `canonical_master.csv`

**主な出力**

- `pudding_amounts_long.csv`
- `pudding_amounts_bow.csv`
  
---


# フォルダ：/プリンデータセット/compound_scraping

---

# 1. VCF 素材ページの収集と素材対応表の確定

**OAV を計算するために各 canonical 素材へ VCF 素材を対応づける段階**


**目的**
`canonical_master.csv` の素材（ホワイトリストのみ）に対応するvcf 素材名を自動で対応づけて、後続の素材別分子量ppm,OAVを抽出するための準備。クローリング済みのフォルダvcf_ingred_compoundには、vcf素材名をファイル名とするhtmlもしくはpickleが
保存されている。このプログラムは、このVCF素材名（ファイル名）を検索するための素材英語キーワードを生成して、検索
しヒットしたファイル名（vcf 素材名）をcanonical 素材名に対応づけてテーブルかする。

**プログラム**

-   `/compound_scraping/build_ingred_coverage_from_canonical_master.py`

**主な入力**

`canonical_master.csv`
  　　

**主な出力**
-   `ingred_coverage.csv` 手補正して後続で参照

  
## canonical(cookpad正規化素材名)とvcf 素材名対応表の手補正
`ingred_coverage.csv`の対応関係が、後続で正規化素材名をvcf素材名→含有香気分子ppm, OAV
への変換規則を決定するので大変重要

1) 全体的な補正：matched_countに必ず、matched_examplesに入力したvcf素材名の種類数を登録すること（０だと無視される）
2) matched_examples： 明らかに無関係な `vcf_name`があれば削除
3) 欠落補記 :matched_count=0もしくはmatched_examplesの種類がもっとありそうな場合、vcfを手で検索。あった場合、その
   vcf素材名で正確にmatched_examplesに登録する。同時にクローリング済みvcf素材ページの保管フォルダ'vcf_ingred_compound' に、ヒットしたvcf 素材ページを右クリックで保存（ページソースでなくてページのまま保存する）。このときの名前は厳密にmatched_examplesの登録名（つまり分子名）と一致する必要がある）
4) vcf素材ーページのクローリング（オプション）：３）で既存でない素材が多数ある場合は、手作業によらず素材キーワードでvcfをクローリングして該当素材ページを自動で上記の保管フォルダ'vcf_ingred_compound'に書き込むこともできる。プログラムは
- 　`/compound_scraping/selenium_login_v3_stable.py`
vcfは規則的なタイムインターバルでクローリングすると一時的にログインができなくなる（403）。これを回避するために、クローリングの時間に乱数を与えて人が
アクセスしているかのように見せかけるものがこれ。なお、もしログインを拒否された場合１日おくと大抵回復する

#### 不足素材の追加クロール（参考オプション）

**目的**
coverage で不足している素材だけを追加で取得する。

**プログラム**

-   `selenium_login_v3_stable.py`

**主な入力**

-   `.env`
-   `vcf_ingred_name.csv`

**主な出力**

-   `ingred_compounds_html/*.html`
-   `vcf_hit_products.csv`
-   `vcf_session_log.csv`

**主な調整パラメータ**

-   `MAX_KEYWORDS_PER_RUN`
-   `SEARCH_WAIT`
-   `DETAIL_WAIT`
-   `LONG_BREAK_EVERY`
-   `LONG_BREAK_SEC`

---

# 2. 素材ページから分子含有量（ppm）抽出

## 目的

VCF 素材ページから、各素材の含有分子と ppm を抽出する。
量のない分子は参考として残すが、OAV 主特徴量には使わない。

**プログラム**

-   `/compound_scraping/extract_vcf_ingred_ppm_from_coverage_with_proxy.py`

**主な入力**

-   `/dataset/ingred_coverage.csv`
-   `vcf_ingred_compound/` 配下の `.html` / `.pickle`
-   `./compound_research_paper/oav_proxy_compounds_from_master.csv` : vcfに素材がなく、かつ重要素材の場合、論文を検索して（キーワードは、素材名、compounds ppm）もし表があれば、このマスターにppmを登録すると、下記の出力に反映する。なおこのcsvを初期的にchatGPTにつくってもらってもいい。また、論文上の表は、同一の素材について複数サンプルをレンジで記述することが多いので、これもchatGPTに貼り付けると自動的に平均値を計算してくれる。

**主な出力**

-   `vcf_ingred_compound_tables/usable_material_file_match.csv`:上記のvcf素材ページの該当がpickle,htmlともない場合に書き出される（要チェック）
-   `vcf_ingred_compound_tables/vcf_ingredient_compounds_long.csv`
-   `vcf_ingred_compound_tables/vcf_ingredient_compounds_numeric_only.csv`：vcfの素材ページに分子の量表記があったものだけを取り出したもの。 量表記があった分子のみOAV計算するので、このファイルを後続で参照してOAV閾値を取り出す
-   `vcf_ingred_compound_tables/vcf_ingredient_compounds_presence_only.csv`
-   `vcf_ingred_compound_tables/vcf_ingredient_compounds_wide_mg_per_g.csv`
-   `vcf_ingred_compound_tables/vcf_compound_url_master.csv`：vcfの分子のページをクローリングするためのページURL（クローリング済みの分子は使わない）
-   `vcf_ingredient_compounds_numeric_canonical_aggregated.csv`

**手補正**
`oav_proxy_compounds_from_master.csv`で、chatGPTが提案した素材含有分子についてvcfでcommpound検索し、ヒットしたら
その分子名をこのファイルのcompound カラムに書き込む。また、ヒットした分子ページのthreshold(OAV)ページを開いて、`threshold`フォルダに名前をつけて保存（ファイル名は、vcfの分子名）する。こうしておくと、後述の追加クローリング対象分子から除外されるので重要。

---

## 分子量ppmの計算
`/dataset/ingred_coverage.csv`で、素材に複数のvcf素材名が対応づいている場合は、その全ての分子データを取り出し、重複があればそれらの平均を、
なければ、すべての量をそのまま取り込む。なお、分子量の表記と計算処理は以下の通り。

VCF 素材ページには分子含有量が ppm で載る。

-   1 ppm ≈ 1 mg/kg
-   したがって

mg_per_g=ppm1000
text{mg_per_g} = frac{text{ppm}}{1000} mg_per_g=1000ppm

範囲表記なら平均をとる。

### 例

-   `0.1 - 0.5 ppm`

なら

ppm_mean=0.1+0.52=0.3text{ppm_mean} = frac{0.1 + 0.5}{2} = 0.3ppm_mean=20.1+0.5=0.3 mg_per_g=0.3/1000text{mg_per_g} = 0.3 / 1000mg_per_g=0.3/1000



## 重要

この段階で、各素材に対して複数の分子が付きます。
また `vcf_compound_url_master.csv` により、**各分子の threshold ページ URL** を後段で参照できます。

---

# フォルダ：/compound_flavor_profile

---
## 2.2 香気分子にもとづく構造パターンのマッピング

cookpad素材名に対応づけられた香気分子名とppmのテーブルにもとづき、pubChem APIを使って分子名検索により、各分子の分子構造パターンを取りだしてテーブル化する。

これは、モデルによる結果の意味解釈用。構造パターンからある程度の香りプロファイルがわかるのでOAV分子パターンからレシピがどのような香り特徴かを分布としてプロファイリングできる。

- 入力テーブル:`vcf_ingredient_compounds_numeric_canonical_aggregated.csv`(/compound_scraping/extract_vcf_ingred_ppm_from_coverage_with_proxy.pyからの出力)

- 構造パターンと香りプロファイルの対応

```python

STRUCTURE_TO_AROMA = {
"lactone": ["milky", "creamy", "peach"],
"furan": ["caramel", "sweet", "heated"],
"pyrazine": ["roasted", "nutty", "earthy"],
"terpene": ["citrus", "herbal", "floral"],
"ester": ["fruity", "sweet"],
"aldehyde": ["green", "fresh", "citrus"],
"ketone": ["buttery", "creamy"],
"alcohol": ["fresh", "mild"],
"acid": ["sour", "sharp"],
"sulfur": ["sulfurous", "meaty", "onion", "garlic"],
"other": ["neutral"]
}
```

- このテーブルによる解析方針

モデルによる解析結果に対して、人気レシピのOAV香気ベクトルから、主に何の素材が寄与しているかまで遡れる。

**重要分子 → 主寄与素材 → レシピの素材バランス**

- pubChem API参考資料

https://pubchem.ncbi.nlm.nih.gov/docs/pug-rest

https://zenn.dev/manase/scraps/2a9ed6afc11b87

**プログラム**

`/compound_flavor_profile/pubchem_structure_aroma_table_builder.py`

**主な出力**

- **分子×素材 long 表**

「この分子はどの素材に何 ppm あるか」を保持

- **分子 master 表**

PubChem 情報と構造カテゴリを1行1分子で保持


---

# フォルダ：/compound_scraping

---

# 3. 分子 OAV threshold ページの収集

## 3-1. 既存 threshold pickle の有無確認

**目的**
OAV 計算に使う分子のうち、既存 threshold ファイルがあるかを確認し、追加クロール対象を決める。

**プログラム**

-   `check_threshold_pickle_coverage.py`

**主な入力**

-   `vcf_ingredient_compounds_wide_mg_per_g.csv`
-   `vcf_ingredient_compounds_numeric_only.csv`
-   `threshold/*.pickle　.html`

**主な出力**
サブディレクトリ中に書き出す
THRESHOLD_DIR = "./threshold"
OUTPUT_DIR = "./vcf_ingred_compound_tables"
-   `compound_threshold_pickle_coverage.csv`
-   `compound_threshold_pickle_found.csv`
-   `compound_threshold_pickle_crawl_targets.csv`
-   `compound_threshold_no_T_flag.csv`
-   `compound_threshold_pickle_summary.csv`

**主な調整パラメータ**

-   `THRESHOLD_DIR`



## 判定ロジック

`vcf_ingredient_compounds_numeric_only.csv` に含まれる `cmp_flag` を見て、

-   `T` を含む分子だけ threshold 対象
-   `T` がなければ threshold クローリング対象外

とします。


---

# フォルダ：/compound_scraping

---

## 3-2. 不足分子だけ threshold を追加取得

**目的**. 
crawl target だけ VCF の分子詳細 URL にアクセスして threshold ページを保存する。

**プログラム**

-   `crawl_threshold_compounds_stable.py`

**主な入力**

-   `.env`
-   `compound_threshold_pickle_crawl_targets.csv`
-   `vcf_compound_url_master.csv`

**主な出力**

-   `threshold/*.pickle`
-   `threshold_crawl_session_log.csv`


---

# フォルダ：/compound_scraping

---

# 4. threshold master 作成

## 目的

プリン対象素材に実際に出てくる分子だけを対象に、threshold をスクレイピングしてユニーク master を作る。


**プログラム**

-   `build_target_oav_threshold_master.py`

**主な入力**

-   `vcf_ingredient_compounds_long.csv`
-   `threshold/*.pickle *.html`

**主な出力**

-   `target_compound_threshold_file_match.csv`
-   `target_threshold_observations_long.csv`
-   `target_oav_threshold_master.csv`
-   `target_oav_threshold_missing.csv`
-   `target_oav_threshold_summary.csv`

**主な調整パラメータ**

-   `SOURCE_FILTER_MODE = "all"` または `"numeric_only"`

---

## ユニーク化ルール

各分子について：

1.  `OW` 優先
2.  なければ `FW`
3.  その中で `r` 優先
4.  `r` がなければ `d`
5.  `d` は平均して `×5`
6.  最後に `×1000` して `ug/L`

この値が `target_oav_threshold_master.csv` に保存される。


---

# フォルダ：compound_flavor_profile

---


## 4.2 OAV threshold estimate値による補完
上記で獲得できるthresholdは、ぷりんの場合、抽出した分子量の種類数の26%程度。残りがOAV特徴量作成にあたって欠測になる。
そこで、以下のようなルールで類似分子からimpute thresholdを計算し、`target_oav_threshold_master_imputed.csv`
に書き出す。このレイアウトは`target_oav_threshold_master.csv`に、estimateの根拠、あるいはそもそも香り分子でない
（構造パターンにあてはまらない）分子などの情報を列追加したものである。なお、vcfから取り出したthreshold, imputed 
thresholdとも、上記target_oav_threshold_master.csvと同じ`unique_threshold_ug_per_L`というカラムに
書き込むので後続のプログラムは影響ない。

**プログラム**
- `compound_flavor_profile/impute_target_oav_threshold_master.py`
  
**入力ファイル**
`../compound_scraping/vcf_threshold_master_tables/target_oav_threshold_master.csv`
 `vcf_compounds_pubchem_structure_aroma_enriched.csv`

**出力ファイル**
`target_oav_threshold_master_imputed.csv`

---

# フォルダ：/compound_scraping

---


# 5. OAV ベース特徴量作成
計算式は、スライド参照

## 目的

正規化済みレシピを分子別 OAV proxy ベクトルへ変換する。
また、threshold が無い分子・砂糖などの非 OAV 素材も補助特徴量にする。

## 5.1 OAV計算対象レシピのフィルタ
ホワイトリスト素材では十分に説明できないようなレシピ、もしくはプリンの基本素材（卵、牛乳）が欠落している
ようなレシピをフィルタしてOAV計算対象外とする

### フィルタ条件

1) ホワイトリスト重量/総重量　比率. 
ホワイトリスト対象素材(core ing, extended ing)の重量が0.8（変更可能）以上のレシピだけをOAV計算対象にする。
../normalize_ingredname/canonical_master.csv に登録されたホワイトリスト素材をもとに
./recipe_filter/pudding_core_recipes.csv　からnon whiteに相当する素材を検出し、それらの分量をグラム
換算し、ホワイトリストからのグラム換算データ　../normalized_ingred_dataset/pudding_amounts_bow.csv
と合計すると、レシピ毎のbest effort総重量(欠測値、正規表現マッチもれ)が計算できる。以下の条件のレシピだけが
OAV計算対象になる。
$\frac{\text{white list gram}}{\text{best effort total gram}} \ge 0.8$ 
総重量とホワイトリストのギャップが大きすぎると、OAVの計算の信頼性が低くなる。例えば、ぷりんに定番な
素材をホワイトリストから見逃している可能性がある。

    注意；ブラックリストフィルタはプリンとは異なるレシピを除外するための処理だが、こちらは、プリンなのに定番素材（ホワイト
リスト）とは異なる素材から強い影響をうけるようなレシピ、つまりホワイトリスト以外の香りがあって、測定してないデータを含むことになる。これを除外するためのフィルタ。

2) 基本素材有無. 
このフィルタ条件は、ぷりんの基本素材なのにあるべき素材が分量表記の正規表現アンマッチなどで拾えていないものを除外する最後の砦でもある
   卵、牛乳が素材に含まれる
   -   **milk > 0**
   -   **egg > 0**
3) CORE素材重量合計が異常値でない
   卵、牛乳、水の重量合計が閾値以下でない. 

**条件変更のためのパラメータ**

```python
WHITE_RATIO_THRESHOLD = 0.80 # 1)の条件
MIN_BULK_G = 50.0 # 3)の条件
REQUIRE_MILK = True # 2) の条件
REQUIRE_EGG = True
```


**プログラム**
- `OAV_filter_recipes_nonwhite_ratio_whitelist_output.py`

**主な入力**
- `../recipe_filter/pudding_core_recipes.csv'`
- `../normalize_ingredname/canonical_master.csv`
- `./normalized_ingred_dataset/pudding_amounts_bow.csv`

**主な出力**
-  `recipe_oav_feature_tables/pudding_amounts_bow_whitelist_only_white_ratio_ge_08_best_effort.csv`:OAV特徴量プログラムの入力データ（ホワイトリスト素材だけになっている）
-  `pudding_recipe_excluded_with_reasons_best_effort.csv`：フィルタ条件で除外されたレシピの一覧と除外要因

**重要**
`pudding_recipe_excluded_with_reasons_best_effort.csv`を見て除外レシピに共通する重要な素材がないかをチェックすること。

## 5.2 OAV特徴量作成
上記でフィルタしたレシピデータセットからOAVデータセットを作成する
数式は、スライド参照
なお、総重量Mrはホワイトリスト素材総重量>=0.8で近似している。best effortベースで取り出した
総重量でもOKだが、OAV計算対象素材がホワイトリスト素材なので、それにあわせることにした。

なお、vcf だけからのthreshold にもとづくOAVデータセットか、上記のimputed も含む補完　thresholdにもとづく
OAVデータセットを作成するかを冒頭で聞いてくるので、それに応じてOAV特徴データを出力する
y: target_oav_threshold_master_imputed.csvを参照
n: target_oav_threshold_master.csvを参照
impute_mode = input('use impute threshold ? y/n ')


**プログラム**

-   `build_recipe_oav_features_whitelist_best_effort_strict.py`

**主な入力**

-   `pudding_amounts_bow_whitelist_only_white_ratio_ge_08_best_effort.csv`：上記でフィルタした素材分量データセット
-   `vcf_ingred_compound_tables/vcf_ingredient_compounds_numeric_only.csv`
-   `vcf_threshold_master_tables/target_oav_threshold_master.csv`

**主な出力**

-  "recipe_Mr_best_effort_whitelist.csv"
-   "recipe_compound_Cprime_OAV_logOAV_whitelist_best_effort_long.csv"
-  "recipe_Cprime_whitelist_best_effort_wide_from_grams.csv":レシピ別含有分子量特徴量　（素材の分子濃度ppmに素材分量をかけて総和）
-   "recipe_oav_whitelist_best_effort_wide_from_grams.csv":OAV特徴量データセット（上記のレシピ別含有分子量特徴量の分子と列数が一致
つまり閾値がないものも含んでいる。）
    save_df(recipe_log_oav_wide, "recipe_log1p_oav_whitelist_best_effort_wide_from_grams.csv")：logOAV特徴量データセット（同様に閾値がないものも含む）

    save_df(recipe_oav_wide_nonzero, "recipe_oav_whitelist_best_effort_wide_from_grams_nonzero_only.csv")：OAV特徴量データセット。閾値該当ないものを除外　次の入力データセット
    save_df(recipe_log_oav_wide_nonzero, "recipe_log1p_oav_whitelist_best_effort_wide_from_grams_nonzero_only.csv")：logOAV特徴量データセット。閾値該当ないものを除外　次の入力データセット

## 5.3 香気分子thresholdのカバレッジ評価
5.2の出力列は、vcfから濃度ppmを検出できた素材含有分子が全て並んでいるデータセット"recipe_oav_whitelist_best_effort_wide_from_grams.csv"と、thresholdが存在した分子だけが並んでいるデータセット
"recipe_oav_whitelist_best_effort_wide_from_grams_nonzero_only.csv"の差が、分子thresoldの欠測である。
ぷりんの場合、nonzero / include_zero は26% つまり、impute_mode = input('use impute threshold ? y/n ')で
n とすると欠測値が大きすぎることがわかる。y にすると97%くらいになる

なお、この比率は正確には以下の式でもとめるべき。otherとは、分子のうちテルペン、エルテルなど香気構造をもたない
分子。これは一般に香りをもたない分子なので、別途作成した、香気分子をpubChemから構造パターンにマッピングするテーブル
を参照して、otherを参照して以下の式を計算する。これが正確なカバレッジである。これは論文向けの重要なエビデンス

**(zero含まない分子数−nonzero側other数)/(zero含む分子数−全体other数)**

このカバレッジレートを計算するプログラム

**/compound_scraping/aaai_oav_coverage_report.py**

**入力ファイル**
"recipe_oav_whitelist_best_effort_wide_from_grams.csv"
recipe_oav_whitelist_best_effort_wide_from_grams_nonzero_only.csv"
"vcf_compounds_pubchem_structure_aroma_enriched.csv"

**出力ファイル**
"recipe_oav_feature_tables/aaai_oav_coverage_table_for_paper_integrated.csv"

## 5.4 香気活性分子ランキング
レシピデータセットで、香気分子別に香りの強さにどれくらいコンスタントにきくかを指標化する

**プログラム**
- `aroma_active_compound_ranking.py`

**出力**
-   **total OAV が高い分子**
    レシピ全体で強く効いている分子
    `compound_aroma_activity_rank_by_total_oav.csv`
-   **active rate が高い分子**：
    `compound_aroma_activity_rank_by_active_rate_oav_gt_1.csv`
    出現したときに安定して香気的に効く分子
-   **mean OAV が高い分子**
    平均的に強い分子
-   **max OAV が高い分子**
    一部レシピで非常に強く効く分子

---

# フォルダ：/recipe_step_feature

---

# 6. 調理工程特徴量作成

5.でフィルタリングしたデータセット*に基づき、5つの調理工程特徴量を作成する。詳細はスライド参照。

*卵、牛乳のような基本素材がないレシピ、ホワイトリスト素材の総重量がレシピ総重要の0.8以下のレシピは、信頼性がないレシピとして除外した結果のデータ。調理工程特徴もこれに限定

1) タンパク凝固スコア
2) ゲル化凝固スコア
3) メイラードフラグ
4) カラメルフラグ
5) 蒸すフラグ
6) 焼くフラグ

**プログラム**

-   `reaction_feature_builder_v4_filtered.py`

**主な入力**

-   `compound_scraping",
    "recipe_oav_feature_tables",
    "pudding_amounts_bow_whitelist_only_white_ratio_ge_08_best_effort.csv"`
-   `p"recipe_filter",
    "pudding_core_recipes.csv",`
    この中の `steps_combined`

**主な出力**

-   `reaction_material_features_filtered.csv`
これが、調理工程特徴量を網羅しており、次のプログラムへの入力になる

---

# フォルダ　：/final_dataset

---

# 7. OAV 特徴量 + 調理工程特徴量の統合と教師ラベル 2 値化
教師ラベルは以下のようにつくれぽ数で２値化する（プログラム内の閾値パラメータ）
HIGH_THRESHOLD = 10　：　つくれぽ数１０以上が高評価
LOW_MIN = 1　：つくれぽ数　2>= x >=1 が普通評価
LOW_MAX = 2

**プログラム**

-   `build_final_binary_dataset_v5_split.py`



## 主な出力

-   `recipe_binary_classification_dataset_oav_filtered.csv`:oavベース　モデル入力データセット
-   `recipe_binary_classification_dataset_logoav_filtered.csv.csv`：log oavベース　モデル入力データセット
-   `recipe_binary_classification_dataset_minimal_filtered.csv` : OAV値トップN　TOP_K_OAV_FEATURES = 50
  　このファイルは人の知覚が一度にせいぜい10種類程度の香りしか知覚できないので、例えば10✖️５クラスタ次元に削減して問題ないという考え方にもとづく



---

# フォルダ　：　/egg_milk_dataset

---


# 8. OAV特徴量　と風味の教師ラベル２値化によるデータセット
つくれぽ数でなくて、以下のような風味の知覚をegg rich, milk richの２値ラベルにしてデータセットを作るつくれぽ数とOAVには相関がないことがわかり、こちらに変更。調理工程は特徴量に入れていないが加味すると更に面白いかもしれない。

この出力ファイルをbinary mixture NNモデルの./OAV_data/配下にコピーして、binary_gate_NN/bin_gate_MOE_Bayes_noClusterlabel.py　を実行すると、モデルでの評価ができる

なお特徴量は以下の４種類

1) 素材の分量　grams
2) 素材に含まれる分子量　cprime
3) 素材の分子OAV oav
4) 素材の分子log OAV log1p_oav　

これらについてそれぞれ、
1) ゼロを含む特徴量
2) ゼロを除く特徴量 **特に上記のlog OAVの場合、値が0とは欠測でなくて閾値を超えない、つまり香ってこない分子を除くことを意味するので重要**
3) 相関が大きい特徴量topN **(Nはline 446 あたりap.add_argument("--topn_list", default="10,20,200,500")で指定する。このNの種類数分データセットが作られる)**


ERCEPTION_DICT: Dict[str, Dict[str, float]] = {
    "egg_rich_strong": {
        "濃厚": 1.0,        "コク": 1.0,        "コクがある": 1.0,        "卵感": 2.0,        "たまご感": 2.0,        "卵の味": 2.0,        "たまごの味": 2.0,        "卵が濃い": 2.0,        "たまごが濃い": 2.0,        "卵黄": 2.0,        "黄身": 1.5,        "カスタード": 2.0,        "カスタード感": 2.0,        "カスタードプリン": 2.0,        "卵たっぷり": 2.0,        "たまごたっぷり": 2.0,        "リッチ": 1.0,        "贅沢な味": 1.0,        "深い味": 1.0,        "まったり": 1.0,
    },
    "egg_rich_support": {
        "焼きプリン": 1.0,        "蒸しプリン": 1.0,        "昔ながら": 1.0,        "固め": 1.0,        "硬め": 1.0,        "しっかり": 0.8,        "もっちり": 0.8,        "ずっしり": 0.8,        "ねっとり": 1.0,        "もったり": 1.0,
    },
    "milky_strong": {
        "ミルク": 1.5,        "ミルキー": 1.5,        "牛乳感": 2.0,        "牛乳の味": 2.0,        "ミルク感": 2.0,        "クリーミー": 1.5,        "クリームっぽい": 1.5,        "ミルクっぽい": 1.5,        "まろやか": 1.0,        "やさしい味": 1.0,        "優しい味": 1.0,        "あっさり": 1.0,        "さっぱり": 1.0,        "ミルクプリン": 2.0,        "牛乳プリン": 2.0,        "ババロア": 1.5,        "ババロアみたい": 2.0,        "パンナコッタ": 1.5,        "パンナコッタみたい": 2.0,
    },
    "milky_support": {
        "なめらか": 0.7,        "ふるふる": 0.8,        "ふわとろ": 0.8,        "とろける": 0.6,        "やわらか": 0.5,        "柔らか": 0.5,        "ぷるぷる": 0.5,
    },
    "neutral_texture": {
        "とろ": 0.0,        "とろとろ": 0.0,
    },
}

**プログラム**

-  `/egg_milk_dataset/build_recipe_oav_features_with_composition_labels_corr_nonzero.py`

**出力ファイル**
crrelation tablesフォルダ中にいかのように書き出す

recipe_log1p_oav_whitelist_composition_labeled_wide_nonzero_only.csv
recipe_oav_whitelist_composition_labeled_wide_nonzero_only.csv
recipe_grams_whitelist_composition_labeled_wide_nonzero_only.csv
recipe_Cprime_whitelist_composition_labeled_wide_nonzero_only.csv
recipe_grams_top200_by_abs_corr.csv
recipe_cprime_top200_by_abs_corr.csv"
recipe_oav_top200_by_abs_corr.csv"
ecipe_log1p_oav_top200_by_abs_corr.csv"
recipe_oav_whitelist_composition_labeled_wide.csv"
recipe_log1p_oav_whitelist_composition_labeled_wide.csv"
recipe_grams_whitelist_composition_labeled_wide.csv"
recipe_Cprime_whitelist_composition_labeled_wide.csv"


---

# フォルダ　：　/egg_milk_dataset

---


# 9. binary mixture NNモデルからのクラスタリング特徴の解析
上記と同じフォルダにbinary NNモデルでクラスタリングした結果ファイルにもとづいて

- クラスタ重心の特徴を分子毎のflavor profile,
- 分子の構造パターン毎のflavor profile
- 当該レシピの素材構成に遡って素材構成から分析する

プログラム。

binary mixture NNの出力を入力にするため以下のファイルをこのフォルダにコピーすること
egg_milk_dataset/effective_feature_toy_inputdep.csv
egg_milk_dataset/gate_mixture_toy_inputdep.pt


## 1. クラスタ重心の分子特徴・flavor profile
**目的**
`effective_feature_toy_inputdep.csv` の `*_z`、つまりモデルの実効特徴量から、クラスタごとの代表分子を出す処理

**対応プログラム**


- analyze_effective_z_clusters.py

**主な入力**


effective_feature_toy_inputdep.csv
../compound_flavor_profile/vcf_compounds_pubchem_structure_aroma_enriched.csv


**主な処理**


cluster k の分子 d の重心
= pred_cluster == k のサンプルにおける d_z の平均


あわせて、

effective_z_mean
effective_z_abs_mean
effective_z_median
nonzero_rate

を出します。

その後、分子名を PubChem/VCF 由来のメタ情報と結合し、

structure_category
aroma_primary
aroma_secondary
aroma_tags

を付けます。

**主な出力**


cluster_data/cluster_centroid_effective_z.csv
cluster_data/cluster_top30_features.csv
cluster_data/cluster_centroid_effective_z_with_metadata.csv
cluster_data/metadata_match_diagnostics.csv
cluster_data/aroma_primary_distribution_top30.csv
cluster_data/aroma_secondary_distribution_top30.csv
cluster_data/cluster_top30_features_subplots.png

---

## 2\. 分子の構造パターンごとの flavor profile

これも同じく、


analyze_effective_z_clusters.py


が対応しています。

**主な処理**

クラスタごとの上位分子 Top30 を取り出し、


structure_category


ごとに `effective_z_mean` を合計します。

つまり、


cluster k においてester / lactone / aldehyde / ketone / furan ...がどれくらい支配的か


を集計します。

さらに、その構造カテゴリ内で支配的な香り属性として、


top_aroma_primary

top_aroma_secondary


も出しています。

**主な出力**


cluster_data/cluster_structure_category_summary_top30.csvcluster_data/cluster_structure_category_subplots.png


このファイルが、まさに


クラスタ → 構造カテゴリ → 香りプロファイル


の要約です。

---

## 3\. レシピ素材構成に遡る分析

**対応プログラム**


analyze_molecule_sources.py


また、同内容の配布用パッケージとして、


molecule_source_decomposition_package/analyze_molecule_sources.py


も入っています。

**主な入力**


effective_feature_toy_inputdep.csv
correlation_tables/recipe_grams_whitelist_composition_labeled_wide.csv
../compound_scraping/vcf_ingred_compound_tables/vcf_ingredient_compounds_long.csv

必要に応じて、


cluster_data/cluster_top30_features.csvclass_contribution/cluster_top30_abs_contributions.csv


などを `--top_features_csv` に指定できます。

**主な処理**

まず、クラスタごとの素材平均量を q で重み付けして計算します。

cluster k の素材 m の平均量= Σ_n q_nk * grams_nm / Σ_n q_nk

次に、素材 m が分子 d をどれくらい含むか、

mg_per_g

を使って、分子 d の素材由来量を計算します。

source_mass_kmd= cluster k の素材 m 平均量 × 素材 m 中の分子 d の mg_per_g

さらに、分子 d について素材ごとの比率を出します。

source_ratio_kmd= source_mass_kmd / Σ_m source_mass_kmd


これにより、

```
cluster 2 の重要分子 A は、牛乳由来 70%、卵由来 20%、バニラ由来 10%
```

のように解釈できます。

**主な出力**


ingredients_ratio_incompounds/cluster_ingredient_mean_weighted.csv
ingredients_ratio_incompounds/grams_column_diagnostics.csv
ingredients_ratio_incompounds/cluster_top_molecules_for_source.csv
ingredients_ratio_incompounds/cluster_top_molecule_source_composition.csv
ingredients_ratio_incompounds/source_analysis_diagnostics.csv


**図出力**


ingredients_ratio_incompounds/cluster0_top20_ingredients.png
ingredients_ratio_incompounds/cluster1_top20_ingredients.png
ingredients_ratio_incompounds/cluster0_top30_molecule_source_stacks.png
ingredients_ratio_incompounds/cluster0_top30_molecule_source_mass_stacks.png


## 3. 分類寄与度から見る分子・構造カテゴリ分析

**目的**
クラスタ特徴ではなく、分類器の重みまで使って、どの分子が egg_rich / milky 判定に効いたか
をクラスタ別に見る処理

**対応プログラム**

```
analyze_moe_contributions.py
```


**主な入力**

```
effective_feature_toy_inputdep.csv
gate_mixture_toy_inputdep.pt
../compound_flavor_profile/vcf_compounds_pubchem_structure_aroma_enriched.csv
```

**主な処理**

概念的には、

```
contribution_nkd = q_nk × w_kd × z_nd
```

を計算します。

raw x がある場合は、

```
q_nk × w_kd × x_nd × s_nkd
```

も使える設計です。

**主な出力**

class_contribution/inferred_classifier_weights.csv
class_contribution/cluster_feature_contributions_with_metadata.csv
class_contribution/cluster_top30_abs_contributions.csv
class_contribution/cluster_top30_positive_contributions.csv
class_contribution/cluster_top30_negative_contributions.csv
class_contribution/cluster_structure_top30_abs_contrib_summary.csv
class_contribution/cluster_structure_top30_positive_contrib_summary.csv
class_contribution/cluster_structure_top30_negative_contrib_summary.csv



## 全体対応表

| 分析内容 | プログラム | 主な出力先 |
| --- | --- | --- |
| クラスタ重心の分子特徴 | `analyze_effective_z_clusters.py` | `cluster_data/` |
| 分子ごとの flavor profile | `analyze_effective_z_clusters.py` | `cluster_data/*with_metadata.csv` |
| 構造カテゴリごとの flavor profile | `analyze_effective_z_clusters.py` | `cluster_structure_category_summary_top30.csv` |
| 分子の素材由来分解 | `analyze_molecule_sources.py` | `ingredients_ratio_incompounds/` |
| 分類寄与分子の解析 | `analyze_moe_contributions.py` | `class_contribution/` |

一言でいうと、

cluster_data/
  → クラスタはどんな分子・香り構造で特徴づくか

class_contribution/
  → どの分子が分類に効いたか

ingredients_ratio_incompounds/
  → その分子はどの素材由来か

という役割分担です。

# 参考　[香気化合物の構造タイプ別の特徴](香気分子の構造タイプとOAV.md)
