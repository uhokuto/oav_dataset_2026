import pickle

with open('./threshold/1-dodecene.pickle', 'rb') as f:
    comp = pickle.load(f)
print(comp)
