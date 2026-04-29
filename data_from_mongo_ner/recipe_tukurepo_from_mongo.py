
from pprint import pprint



import json
import pandas as pd
from pymongo import MongoClient

# MongoDB接続設定（環境に合わせて変更してください）
client = MongoClient('mongodb://localhost:27017/')
db = client['cookpad_nii_database']

# 2. コレクションの定義
recipe_col = db['recipe_collection']
trepo_col = db['recipe_trepo_collection']


def search_and_structure_recipes(keywords):
    # 1. タイトルでキーワード検索
    

    query = {
        "$or": [
            {"title": {"$regex": kw}} for kw in keywords
        ]
    }
    #query = {"title": {"$regex": keyword}}
    
    recipes = list(recipe_col.find(query))
    
    structured_data = []

    for i,recipe in enumerate(recipes):
        title_id = recipe.get('title_id')
        print(i)
        
        # 2. つくれぽの取得
        tsukurepo_doc = trepo_col.find_one({"title_id": title_id})
        tsukurepo_list = tsukurepo_doc.get('tsukurepo', []) if tsukurepo_doc else []

        # 3. 材料を(名称, 分量)のリストに変換
        ingredients_list = [
            {"name": name, "quantity": qty} 
            for name, qty in recipe.get('ingredient', {}).items()
        ]

        # 4. 調理工程を1ステップずつのリストに変換（キーの数値順にソート）
        process_dict = recipe.get('process', {})
        
        #sorted_steps = [process_dict[k] for k in sorted(process_dict.keys(), key=int)]


        # キーが数字であるものだけを抽出し、それらを数値としてソートしてリスト化する
        sorted_keys = sorted([k for k in process_dict.keys() if k.isdigit()], key=int)
        sorted_steps = [process_dict[k] for k in sorted_keys]

        # もし数字の工程が一つもなかった場合（'none'しかない場合など）のケア
        if not sorted_steps and 'none' in process_dict:
            continue


        # 5. 統合データの作成（JSON用）
        combined = {
            "recipe_id": str(recipe['_id']),
            "title": recipe.get('title'),
            "summary": recipe.get('summery'),
            "ingredients": ingredients_list,
            "steps": sorted_steps,
            "tsukurepo": tsukurepo_list,
            "tsukurepo_count": len(tsukurepo_list)
        }
        structured_data.append(combined)
    
    return structured_data

# --- 実行と書き出し ---
keywords =[]
while True:
    keyword = input('Dish name ')
    if keyword == 'q':
        break
    else:
        keywords.append(keyword)
#keyword = "プリン"

results = search_and_structure_recipes(keywords)



# 1. JSONとして保存
with open(f'recipes_{keywords[0]}.json', 'w', encoding='utf-8') as f:
    json.dump(results, f, indent=4, ensure_ascii=False)

# 2. DataFrameへの変換（学生向けの展開）
import pandas as pd

# 1. リスト形式のデータ（results）をベースにDataFrameを作成
# この時点では ingredients は辞書のリスト、steps と tsukurepo は文字列のリストになっています
df_flat = pd.DataFrame(results)

# 2. 「つくれぽ」をセパレータ（例： " / "）で1つの文字列に結合
# リストの中身を結合し、空の場合は空文字を入れる処理
df_flat['tsukurepo_combined'] = df_flat['tsukurepo'].apply(lambda x: " / ".join(x) if isinstance(x, list) else "")

# 3. 「調理工程」も同様に結合しておくと、CSV出力時に読みやすくなります
df_flat['steps_combined'] = df_flat['steps'].apply(lambda x: " > ".join(x) if isinstance(x, list) else "")

# 4. 「材料」も「名前(分量)」の形式で結合（オプション）
df_flat['ingredients_combined'] = df_flat['ingredients'].apply(
    lambda x: ", ".join([f"{i['name']}({i['quantity']})" for i in x]) if isinstance(x, list) else ""
)

# 不要な元のリストカラムを除去して、見やすい順序で整理
df_final = df_flat[[
    'recipe_id', 'title', 'summary', 
    'ingredients_combined', 'steps_combined', 
    'tsukurepo_combined', 'tsukurepo_count'
]]

# 表示確認
print(f"DataFrameの形状: {df_final.shape}") # (レシピ数, カラム数)
print(df_final.head())

# CSVへの書き出し（Excelで見れるようにエンコーディングを指定）
df_final.to_csv('recipes_one_row_per_recipe.csv', index=False, encoding='utf_8_sig')


print(f"検索結果: {len(results)} 件のレシピが見つかりました。")
count_5plus = len(df_final[df_final['tsukurepo_count'] >= 3])
print(f"つくれぽ3件以上のレシピ数: {count_5plus} 件")
print(df_final.head())