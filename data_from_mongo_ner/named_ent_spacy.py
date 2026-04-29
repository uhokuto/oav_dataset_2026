import spacy
import re
import MeCab
import unicodedata
import json
#print(spacy.prefer_gpu()) # Trueと表示されれば, GPUが使用されます．
class spacy_ner:
    
    def __init__(self):
        self.nlp = spacy.load('ja_ginza')
        ruler = self.nlp.add_pipe("entity_ruler", before="ner", config={"overwrite_ents": True})

        # ラベルは用途に応じて（ここでは例として "DISH"）
        with open("aliases.json","r",encoding="utf-8") as f:
            canonical2aliases=json.load(f)

        patterns=[]
        for canon, aliases in canonical2aliases.items():
            all_names=[canon]+aliases
            for name in all_names:
                if 1<len(name)<=50:
                    patterns.append({"label":"Dish","pattern":name})
        ruler.add_patterns(patterns)
        try:
            self.tagger = MeCab.Tagger("mecabrc -u c:/neologd/NEologd.dic")
        except:
            import os
            
            os.environ["MECABRC"] = "/opt/homebrew/etc/mecabrc"
            neologd_path = "/Users/ueharahiroshi/Dropbox/neologd/neologd.dic"
            
            self.tagger = MeCab.Tagger(f'-u "{neologd_path}"')
        '''
        try:
            self.nlp = spacy.load('ja_ginza_bert_large')
            self.tagger = MeCab.Tagger("mecabrc -u c:/neologd/NEologd.dic")
        except :    
            self.nlp = spacy.load("ja_ginza")  
            import os
            
            os.environ["MECABRC"] = "/opt/homebrew/etc/mecabrc"
            self.tagger = MeCab.Tagger("")
        '''
    def get_ner(self,text_origin):
        
        '''
        text = ['押麦', '水', '豆乳', 'ベジタブル', '裏ごしかぼちゃ', '塩', 'マジックソルト', 'パセリ']
        text = ','.join(text)
        # 分析
        doc = nlp(text)

        # doc.entsに固有表現の情報が入っているので，for文で全部printして中身を確認する．
        for ent,d in zip(doc.ents,doc):
            print(ent.text, ent.label_,d.pos_)
        '''
        ing_name =''
        
        text_origin = unicodedata.normalize('NFKC', text_origin).lower()
        text_origin = text_origin.replace('あれば','').replace('お好みで','').replace('お好みの','').replace('大人用','').replace('お好きな','').replace('例','').replace('残り','')
        #text_origin#+#'が必要'
        en_name = ['BP','HM']
        for e in en_name:
            if e in text_origin:
                ing_name=e
                break
     
       
            
        japanese = re.compile("[一-龥ぁ-んァ-ンー々]")
        
        sentence_list = re.findall(japanese,text_origin)
        text_origin = ''.join(sentence_list)
    
        
        token = self.tagger.parseToNode(text_origin)
        token_filter=''
        #t_pos = []
        while token:
            #print(token.surface,token.feature)
            if '記号' in token.feature or  '句点' in token.feature or  'サ変接続' in token.feature or  '数' in token.feature or '動詞' in token.feature or '接頭詞' in token.feature:
                if len(token_filter) ==0:
                    token_filter = ''
                else:
                    break
            else:
               
                token_filter += token.surface
                #t_pos.append(token.feature)
             
            token = token.next   
    
    
        '''
        text_origin = re.sub('^\d\.' ,'',text_origin)
        text = '材料に'+text_origin
        docs = self.nlp(text)
        
        
        tokens =''
        t_pos =[]
        for token in docs:
            
            if token.pos_ == 'NUM' or token.pos_ == 'PUNCT':
                break
            tokens += token.text
            t_pos.append(token.pos)
        '''
        tokens = '材料：'+token_filter
        doc = self.nlp(tokens)
        
              
        t_pos = ''
        on = 'ng'
        #print(text)
        #print(doc,doc.ents)
        
        if len(doc.ents) != 0 and len(ing_name)==0:
            
            for ent,d in zip(doc.ents,doc):
                #print('d',d,'d.text',d.text,'ent.text',ent.text,'ent',ent,ent.label_,d.pos)
                
                if ent.text in ["水", "お水", "冷水", "お湯","湯", "熱湯", "ぬるま湯"]:
                    ing_name = "水"
                    on = 'ok'
                    ent.label_  = 'water'
                elif ent.label_ in ['Dish','Food_Other','Flora','Food','Mollusc_Arthropod','Flora_Part','Fungus',
                'Animal_Part','Product_Other','Fish','Mammal','Compound'] :
                    ing_name = ent.text
                    on = 'ok'
                #elif on == 'ok':
                #    ing_name += ing_name
                else:
                    ing_name = ent.text            
                t_pos = t_pos  + ent.label_ + ','
        elif len(ing_name)==0:
               
            ing = token_filter
            
       
        
        return on, ing_name, t_pos
        
if __name__ == '__main__':
    
    
    ner = spacy_ner()
    while True:
        nn = input('input word : ')
        if nn =='q':
            break
        result = ner.get_ner(nn)
        print(result)