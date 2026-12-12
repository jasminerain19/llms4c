import pickle
import os
from sklearn.decomposition import PCA
import numpy as np
import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent.parent))
import numpy as np
from sklearn.decomposition import PCA
from dataset_process import build_seq_samples, SeqDataset
from data_processor import GiftCardDataProcessor, worker_init_fn, IDMapper
from collections import defaultdict, deque
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import random
from config import get_args
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)

args = get_args()
seed_split=args.split_seed
set_seed(seed_split)
g = torch.Generator().manual_seed(seed_split)
g_source=torch.Generator().manual_seed(seed_split)

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
save_path=args.dataset_meta_path
with open(save_path, "rb") as f:
    meta_data = pickle.load(f)

inter_users = meta_data["inter_users"]
num_user = meta_data["num_user"]
num_item = meta_data["num_item"]
source_num_user = meta_data["source_num_user"]
source_num_item = meta_data["source_num_item"]
item_mapper = meta_data["item_mapper"]
source_item_mapper = meta_data["source_item_mapper"]
item_bucket = meta_data["item_bucket"]
all_items = meta_data["all_items"]
source_all_items = meta_data["source_all_items"]

train_seq_samples = meta_data["train_seq_samples"]
val_seq_samples = meta_data["val_seq_samples"]
test_seq_samples = meta_data["test_seq_samples"]
source_train_seq_samples = meta_data["source_train_seq_samples"]
source_val_seq_samples = meta_data["source_val_seq_samples"]

train_ds = SeqDataset(train_seq_samples, all_items, args.max_seq_len,1,item_mapper,None)
val_ds = SeqDataset(val_seq_samples, all_items, args.max_seq_len,99,item_mapper,args.target_val_path)
test_ds = SeqDataset(test_seq_samples, all_items, args.max_seq_len,99,item_mapper,args.target_test_path)




train_loader = DataLoader(train_ds, batch_size=args.batch_size, num_workers=8,pin_memory=True,prefetch_factor=2,worker_init_fn=worker_init_fn,shuffle=True,generator=g)
val_loader = DataLoader(val_ds, batch_size=args.batch_size, num_workers=8,pin_memory=True,prefetch_factor=2,worker_init_fn=worker_init_fn,shuffle=False)
test_loader = DataLoader(test_ds, batch_size=args.batch_size,num_workers=8,pin_memory=True,prefetch_factor=2,worker_init_fn=worker_init_fn,shuffle=False)


seed=args.seed
set_seed(seed)

raw_llm_emb = pickle.load(open(args.save_llm_origin_path, "rb"))

llm_emb_A = raw_llm_emb[1:]

all_file = "itm_emb_np"
domainA_file = "{}_A".format(all_file)  # domain A file
domainB_file = "{}_B".format(all_file)  # domain B file
pca_dimension = 128  # the target dimension

source_raw_llm_emb = pickle.load(open(args.save_llm_origin_source_path, "rb"))

llm_emb_B = source_raw_llm_emb[1:]



pcaA = PCA(n_components=pca_dimension)
pca_emb_A = pcaA.fit_transform(llm_emb_A)
pcaB = PCA(n_components=pca_dimension)
pca_emb_B = pcaB.fit_transform(llm_emb_B)


with open(os.path.join("./",
                       "{}_pca{}_seed{}.pkl".format(domainA_file, pca_dimension,seed)), "wb") as f:
    pickle.dump(pca_emb_A, f)

with open(os.path.join("./",
                       "{}_pca{}_seed{}.pkl".format(domainB_file, pca_dimension,seed)), "wb") as f:
    pickle.dump(pca_emb_B, f)


all_dimension = 1024
all_emb = np.concatenate([llm_emb_A, llm_emb_B])

pcaAll = PCA(n_components=all_dimension)
pca_emb_all = pcaAll.fit_transform(all_emb)

with open(os.path.join("./",
                       "{}_all_seed{}.pkl".format(all_file,seed)), "wb") as f:
    pickle.dump(pca_emb_all, f)