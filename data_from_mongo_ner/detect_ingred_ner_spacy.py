import pandas as pd
import codecs
import re
import numpy as np
import pickle
import unicodedata

import json
import math
#import sim_bert

import named_ent_spacy 
#from sim_bert import sim_words
ner = named_ent_spacy.spacy_ner()

file_name=input('dish name?')

json_open = open('recipes_{}.json'.format(file_name), 'r')
json_load = json.load(json_open)

ners = []
count_high = 0
count_normal = 0
for i,recipe in enumerate(json_load): 
    
    
    recipe_id = recipe['recipe_id']

    #ingredients_list = [
    #        {"name": name, "quantity": qty} 

    for ing_quantity in recipe['ingredients']:

        name = ing_quantity['name']
        quantity = ing_quantity['quantity']
    #for name, quantity in recipe['ingredients'].items():
        
        if quantity == '':
            continue
        ok,ner_name,t_pos = ner.get_ner(name) 
        if ok =='ok' :        
            ners.append([ok,ner_name,name,t_pos,recipe_id,recipe['tsukurepo_count']])            
        
        else:
            ners.append([ok,ner_name,name,t_pos,recipe_id,recipe['tsukurepo_count']])
           
    #if i >=200:
    #    break
    print(i)
    

print('no of recipes high/normal',count_high,'/',count_normal)    
ners_df = pd.DataFrame(ners, columns = ['ok/ng','ner_name', 'origin_name','pos','recipe_id','tsukurepo_no'])
with codecs.open("ners_by_recipe{}.csv".format(file_name), "w", "ms932", "ignore") as f: 
    #header=Trueで、見出しを書き出す
    ners_df.to_csv(f, index=False, encoding="ms932", mode='w', header=True)


 
ners_df_grouped = ners_df.groupby('origin_name', as_index = False)

grouped = []
for i, ner in ners_df_grouped:
    print(i)
    #print(ner)
    info = ner.iloc[0,0:4].values.tolist()
    
    
    #print(ner['recipe_id'])
    recipe_ids = ner['recipe_id'].values.tolist()
    count = len(recipe_ids)
    info = info + [count] + [recipe_ids]
    #print(info)
    grouped.append(info)


ners_df_grouped = pd.DataFrame(grouped, columns = ['ok/ng','ner_name', 'origin_name','pos','count','recipe_id'])


with codecs.open("ners{}.csv".format(file_name), "w", "ms932", "ignore") as f: 
    #header=Trueで、見出しを書き出す
    ners_df_grouped.to_csv(f, index=False, encoding="ms932", mode='w', header=True)

with open('ners{}.pickle'.format(file_name), 'wb') as f2:
    pickle.dump(ners_df_grouped , f2)


