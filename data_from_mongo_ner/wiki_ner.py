# build_alias_dict.py

from collections import defaultdict
import time, json, unicodedata, re, os
import requests
from urllib3.util.retry import Retry
from requests.adapters import HTTPAdapter
WIKI = "https://ja.wikipedia.org/w/api.php"
WIKID = "https://www.wikidata.org/w/api.php"
UA = {"User-Agent":"NER-weaklabel/1.0 (contact: your@mail)"}


import time, json, unicodedata, re, os
import requests
from urllib3.util.retry import Retry
from requests.adapters import HTTPAdapter

WIKID = "https://www.wikidata.org/w/api.php"
UA = {"User-Agent": "NER-weaklabel/1.1 (contact: your@mail)", "Connection": "close"}

def make_session():
    s = requests.Session()
    retries = Retry(
        total=6,                # リトライ回数
        backoff_factor=1.5,     # 1.5^n 秒の指数バックオフ
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET", "HEAD", "OPTIONS"],
        raise_on_status=False,
    )
    s.mount("https://", HTTPAdapter(max_retries=retries, pool_connections=10, pool_maxsize=10))
    s.headers.update(UA)
    return s

def norm(s:str)->str:
    s = unicodedata.normalize("NFKC", s)
    s = re.sub(r"[ \t\u3000]+","",s)
    s = re.sub(r"[『』「」\"'`]", "", s)
    return s.strip()

def qids_to_aliases(qids, checkpoint_path="../datasets/qid2alias_ckpt.json", batch_size=20, sleep_sec=0.25):
    """
    Wikidata の QID 配列から ja の label/aliases を取って {QID: set(names)} を返す。
    途中結果を checkpoint_path に保存し、再開可能。
    """
    # 再開：既存チェックポイント
    done = {}
    if os.path.exists(checkpoint_path):
        with open(checkpoint_path, "r", encoding="utf-8") as f:
            ckpt = json.load(f)
        # JSON → set に変換
        done = {q:set(v) for q,v in ckpt.items()}

    remaining = [q for q in qids if q not in done]
    if not remaining:
        return done

    session = make_session()

    for i in range(0, len(remaining), batch_size):
        batch = remaining[i:i+batch_size]
        params = {
            "action": "wbgetentities",
            "ids": "|".join(batch),
            "props": "labels|aliases",
            "languages": "ja",
            "format": "json"
        }

        # 追加の手動リトライ（接続リセット対策）
        for attempt in range(5):
            try:
                r = session.get(WIKID, params=params, timeout=(5, 60))  # (connect, read)
                r.raise_for_status()
                js = r.json()
                break
            except Exception as e:
                # 最後の試行でなければ待って再試行
                if attempt < 4:
                    wait = 1.5 ** attempt
                    time.sleep(wait)
                    continue
                else:
                    # 最後まで失敗：どのQIDで落ちたかを表示し、次へ
                    print(f"[WARN] batch failed at {batch[:3]}... ({len(batch)} ids): {e}")
                    js = {"entities": {}}

        ents = js.get("entities", {})
        for q in batch:
            names = set()
            ent = ents.get(q)
            if ent:
                if "labels" in ent and "ja" in ent["labels"]:
                    names.add(ent["labels"]["ja"]["value"])
                if "aliases" in ent and "ja" in ent["aliases"]:
                    for a in ent["aliases"]["ja"]:
                        names.add(a["value"])
            # 正規化・フィルタ
            names = {norm(x) for x in names if x and 1 < len(x) <= 50}
            if names:
                done[q] = names
            else:
                # 取れなかった場合もキーだけ作っておく（再実行で無限に試さない）
                done.setdefault(q, set())

        # チェックポイント保存（毎バッチ）
        with open(checkpoint_path, "w", encoding="utf-8") as f:
            json.dump({k: sorted(list(v)) for k,v in done.items()}, f, ensure_ascii=False, indent=2)

        time.sleep(sleep_sec)  # スロットリング

    return done









def norm(s:str)->str:
    s = unicodedata.normalize("NFKC", s)
    s = re.sub(r"[ \t\u3000]+","",s)  # 空白系は落とす
    s = re.sub(r"[『』「」\"'`]", "", s)
    return s.strip()

def category_members(cat, cmtype="page|subcat", limit=500, depth=1):
    """カテゴリからページタイトルを収集（必要に応じて）"""
    seen=set(); out=set()
    q=[(cat,0)]
    while q:
        c,d=q.pop(0)
        if c in seen: continue
        seen.add(c)
        params={"action":"query","list":"categorymembers","cmtitle":"Category:"+c,
                "cmlimit":limit,"cmtype":cmtype,"format":"json"}
        r=requests.get(WIKI,params=params,headers=UA,timeout=30); r.raise_for_status()
        js=r.json()
        for m in js.get("query",{}).get("categorymembers",[]):
            ns,title=m["ns"],m["title"]
            if ns==14 and d<depth:  # subcat
                q.append((title.replace("Category:",""), d+1))
            elif ns==0:
                out.add(title)
        if "continue" in js:
            # 追加取得が必要なら簡易ループを書く（省略可）
            pass
        time.sleep(0.1)
    return sorted(out)

def titles_to_qids(titles):
    """wikititles -> {title: QID}"""
    out={}
    for i in range(0,len(titles),50):
        batch=titles[i:i+50]
        params={"action":"query","prop":"pageprops","ppprop":"wikibase_item",
                "format":"json","titles":"|".join(batch)}
        r=requests.get(WIKI,params=params,headers=UA,timeout=30); r.raise_for_status()
        pages=r.json().get("query",{}).get("pages",{})
        for p in pages.values():
            t=p.get("title")
            q=p.get("pageprops",{}).get("wikibase_item")
            if t and q: out[t]=q
        time.sleep(0.1)
    return out
'''
def qids_to_aliases(qids):
    """QID群 -> {QID: set(jaのlabel+aliases)}"""
    out={}
    for i in range(0,len(qids),50):
        batch="|".join(qids[i:i+50])
        params={"action":"wbgetentities","ids":batch,"props":"labels|aliases",
                "languages":"ja","format":"json"}
        r=requests.get(WIKID,params=params,headers=UA,timeout=30); r.raise_for_status()
        ents=r.json().get("entities",{})
        for q,e in ents.items():
            names=set()
            if "labels" in e and "ja" in e["labels"]:
                names.add(e["labels"]["ja"]["value"])
            if "aliases" in e and "ja" in e["aliases"]:
                for a in e["aliases"]["ja"]:
                    names.add(a["value"])
            # 正規化
            names={norm(n) for n in names if 1<len(n)<=50}
            if names:
                out[q]=names
        time.sleep(0.1)
    return out
'''
# 例：料理系カテゴリ（自由に増減OK）
SEEDS = ["日本の料理","麺料理","寿司","丼物","うどん","そば","パスタ料理","中華料理","和菓子","洋菓子","果実","乾燥果実/ドライフルーツ","香辛料","ハーブ","ナッツ"]

if __name__ == "__main__":
    titles=set()
    for c in SEEDS:
        titles.update(category_members(c, depth=1))
    title2qid = titles_to_qids(sorted(titles))
    #qids = list(title2qid.values())
    #qid2alias = qids_to_aliases(qids)

    # 正規名→別名集合の辞書（最初の要素を正規名に）
    qids = list(title2qid.values())
    qid2alias = qids_to_aliases(qids, checkpoint_path="../datasets/qid2alias_ckpt.json", batch_size=20, sleep_sec=0.25)


    canonical2aliases = {}
    for q, names in qid2alias.items():
        if not names: 
            continue
        can = min(names, key=len)
        aliases = sorted(set(names) - {can})
        canonical2aliases[can] = aliases

    with open("../datasets/aliases.json","w",encoding="utf-8") as f:
        json.dump(canonical2aliases, f, ensure_ascii=False, indent=2)



