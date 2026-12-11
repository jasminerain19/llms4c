import json
import pickle
import random
import math
import numpy as np
from dataset_process import build_seq_samples, SeqDataset
from data_processor import GiftCardDataProcessor, worker_init_fn, IDMapper
from collections import defaultdict, deque
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader 
from tqdm import tqdm
from model_user_item import LLMEmbSASRec
from config_2 import get_args
from evaluate_3 import ndcg_at_k_single,evaluate_pop_baseline
import matplotlib.pyplot as plt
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
val_recall_list=[]
val_ndcg_list=[]
epoch_list=[]
norm_mean_list=[]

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
target_train_raw=meta_data["target_train_raw"]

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
torch.autograd.set_detect_anomaly(True, check_nan=False)
# srs_item_emb = pickle.load(open(args.source_item_sasrec_path, "rb"))
# llm_item_emb = pickle.load(open(args.llm_path_pca_source_share, "rb"))
# target_srs_item_emb = pickle.load(open(args.item_sasrec_path, "rb"))
# target_llm_item_emb = pickle.load(open(args.llm_path_pca_share, "rb"))

item_count={}

for rev in target_train_raw:
    item=rev["asin"]
    item=item_mapper.encode(item)
    if item in item_count.keys():
        
        item_count[item]+=1
    else:
        item_count[item]=1

test_recall, test_ndcg,test_detail = evaluate_pop_baseline(test_loader, item_count, item_bucket, item_mapper, topk=10, is_Target=False, inter_users=inter_users, baseline_type="pop")
print(f"Test Recall@10={test_recall:.4f}, NDCG@10={test_ndcg:.4f}")
test_recall, test_ndcg,test_detail = evaluate_pop_baseline(test_loader, item_count, item_bucket, item_mapper, topk=10, is_Target=False, inter_users=inter_users, baseline_type="random")
print(f"Test Recall@10={test_recall:.4f}, NDCG@10={test_ndcg:.4f}")
test_recall, test_ndcg,test_detail = evaluate_pop_baseline(test_loader, item_count, item_bucket, item_mapper, topk=10, is_Target=False, inter_users=inter_users, baseline_type="invpop")
print(f"Test Recall@10={test_recall:.4f}, NDCG@10={test_ndcg:.4f}")