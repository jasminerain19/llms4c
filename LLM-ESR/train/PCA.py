import pickle
import os
from sklearn.decomposition import PCA
from config2 import get_args
import numpy as np
args = get_args()

llm_item_emb = pickle.load(open(args.save_llm_origin_path, "rb"))
real_emb = llm_item_emb[1:]
pca = PCA(n_components=64)
pca_item_emb = pca.fit_transform(real_emb)
padding_pca = np.zeros((1, 64), dtype=np.float32)
pca_item_emb = np.concatenate([padding_pca, pca_item_emb], axis=0)
with open("pca64_itm_emb_np.pkl", "wb") as f:
    pickle.dump(pca_item_emb, f)

pca = PCA(n_components=128)
pca_item_emb = pca.fit_transform(real_emb)
padding_pca = np.zeros((1, 128), dtype=np.float32)
pca_item_emb = np.concatenate([padding_pca, pca_item_emb], axis=0)
with open("pca_itm_emb_np.pkl", "wb") as f:
    pickle.dump(pca_item_emb, f)