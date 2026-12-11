import pickle
import numpy as np
from sklearn.decomposition import PCA
from dataset_process import build_seq_samples, SeqDataset
from data_processor_time import GiftCardDataProcessor, worker_init_fn, IDMapper
from collections import defaultdict, deque
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import random
from config_time import get_args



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

source_train_ds = SeqDataset(source_train_seq_samples, source_all_items, args.max_seq_len,1,source_item_mapper,None)
source_val_ds = SeqDataset(source_val_seq_samples, source_all_items, args.max_seq_len,99,source_item_mapper,args.source_val_path)
train_ds = SeqDataset(train_seq_samples, all_items, args.max_seq_len,1,item_mapper,None)
val_ds = SeqDataset(val_seq_samples, all_items, args.max_seq_len,99,item_mapper,args.target_val_path)
test_ds = SeqDataset(test_seq_samples, all_items, args.max_seq_len,99,item_mapper,args.target_test_path)



source_train_loader = DataLoader(source_train_ds, batch_size=args.batch_size,num_workers=8,pin_memory=True,prefetch_factor=2,worker_init_fn=worker_init_fn,shuffle=True,generator=g_source)
source_val_loader = DataLoader(source_val_ds, batch_size=args.batch_size, num_workers=8,pin_memory=True,prefetch_factor=2,worker_init_fn=worker_init_fn,shuffle=False)

train_loader = DataLoader(train_ds, batch_size=args.batch_size, num_workers=8,pin_memory=True,prefetch_factor=2,worker_init_fn=worker_init_fn,shuffle=True,generator=g)
val_loader = DataLoader(val_ds, batch_size=args.batch_size, num_workers=8,pin_memory=True,prefetch_factor=2,worker_init_fn=worker_init_fn,shuffle=False)
test_loader = DataLoader(test_ds, batch_size=args.batch_size,num_workers=8,pin_memory=True,prefetch_factor=2,worker_init_fn=worker_init_fn,shuffle=False)


seed=args.seed
set_seed(seed)
raw_llm_emb = pickle.load(open(args.save_llm_origin_path, "rb"))
total_rows = raw_llm_emb.shape[0]
padding_row = raw_llm_emb[0:1]
real_emb = raw_llm_emb[1:]

pca = PCA(n_components=1536,whiten=False)

#=====源域================
source_raw_llm_emb = pickle.load(open(args.save_llm_origin_source_path, "rb"))
source_total_rows = source_raw_llm_emb.shape[0]
source_padding_row = source_raw_llm_emb[0:1]
source_real_emb = source_raw_llm_emb[1:]
#=====源域================
total_emb=np.concatenate([source_real_emb, real_emb], axis=0)

pca.fit(total_emb)
source_real_emb_pca = pca.transform(source_real_emb)
target_real_emb_pca = pca.transform(real_emb)

source_padding_pca = np.zeros((1, 1536), dtype=np.float32)
target_padding_pca = np.zeros((1, 1536), dtype=np.float32)
source_emb_pca_full = np.concatenate([source_padding_pca, source_real_emb_pca], axis=0)
target_emb_pca_full = np.concatenate([target_padding_pca, target_real_emb_pca], axis=0)

print("原始shape:", raw_llm_emb.shape)
print("PCA后shape:", target_emb_pca_full.shape)
print("原始shape:", source_raw_llm_emb.shape)
print("PCA后shape:", source_emb_pca_full.shape)
with open(args.llm_path_pca_share, "wb") as f:
    pickle.dump(target_emb_pca_full, f)
with open(args.llm_path_pca_source_share, "wb") as f:
    pickle.dump(source_emb_pca_full, f)