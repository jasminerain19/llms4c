import json
import pickle
import random
import math
import numpy as np
from data import SeqDatasetAllUser
from data_processor import GiftCardDataProcessor, worker_init_fn, IDMapper
from collections import defaultdict, deque
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from LLMESR_freeze import LLMESR_SASRec
from config import get_args
from evaluate_metrics import ndcg_at_k,evaluate_seq
import matplotlib.pyplot as plt
import os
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
target_train_raw = meta_data["target_train_raw"]
target_val_raw   = meta_data["target_val_raw"]
target_test_raw  = meta_data["target_test_raw"]
source_train_raw = meta_data["source_train_raw"]
source_val_raw   = meta_data["source_val_raw"]
user_mapper= meta_data["user_mapper"]
max_len=args.max_len
train_ds = SeqDatasetAllUser(args,num_item,max_len,user_mapper,target_train_raw,None,None,None,1,item_mapper)
val_ds=SeqDatasetAllUser(args,num_item,max_len,user_mapper,target_train_raw,target_val_raw,None,args.target_val_path,99,item_mapper)
test_ds=SeqDatasetAllUser(args,num_item,max_len,user_mapper,target_train_raw,target_val_raw,target_test_raw,args.target_test_path,99,item_mapper)


train_loader = DataLoader(train_ds, batch_size=args.batch_size, num_workers=0,worker_init_fn=worker_init_fn,shuffle=True,generator=g)
val_loader = DataLoader(val_ds, batch_size=args.batch_size, num_workers=0,worker_init_fn=worker_init_fn,shuffle=False)
test_loader = DataLoader(test_ds, batch_size=args.batch_size,num_workers=0,worker_init_fn=worker_init_fn,shuffle=False)




seed=args.seed
set_seed(seed)
torch.autograd.set_detect_anomaly(True, check_nan=False)
num_user = len(user_mapper.str2id.keys())
model = LLMESR_SASRec(user_num=num_user, item_num=num_item, device=device, args=args).to(device)
opt = torch.optim.Adam(model.parameters(), lr=args.lr)

best_recall = 0.0
patience_cnt = 0
for ep in range(args.epoch):
    model.train()
    total_loss = 0.0
    total_reg_loss=0.0
    total_align_loss=0.0
    
    pbar = tqdm(train_loader, desc=f"Epoch {ep}")

    for batch in pbar:
    
        seq = torch.stack(batch["seq"]).long().to(device)
        seq = seq.T
        # print(seq[0])
        pos= torch.stack(batch["pos"]).long().to(device).T
        # print(pos[0])
        neg = torch.stack(batch["neg"]).long().to(device)
        neg = neg.T
        # print(neg[0])
        positions = torch.stack(batch["positions"]).long().to(device).T
        # print(positions[0])
        sim_seq=batch["sim_seq"].long().to(device)
        sim_seq=sim_seq
        sim_positions = batch["sim_positions"].long().to(device)
       
        loss,reg_loss,align_loss= model(
            seq=seq, pos=pos, neg=neg, positions=positions,sim_seq=sim_seq,sim_positions=sim_positions
        )
        
        opt.zero_grad()
        loss.backward()
        opt.step()
        total_loss += loss.item()
        total_reg_loss+=reg_loss.item()
        total_align_loss+=align_loss.item()
        
    avg_loss = total_loss / len(train_loader)
    avg_reg_loss = total_reg_loss / len(train_loader)
    avg_align_loss = total_align_loss / len(train_loader)
    
    print(f"Epoch {ep:03d} | avg_total={avg_loss:.4f} | avg_align_loss={avg_align_loss:.4f} | avg_reg={avg_reg_loss:.4f} ")
  
    model.eval()
    with torch.no_grad():

        recall10, ndcg10,_ = evaluate_seq(model, val_loader, num_item,source_num_item,item_bucket,item_mapper, topk=10, device=device,inter_users=inter_users)
        

    print(f"Val Recall@10={recall10:.4f}, NDCG@10={ndcg10:.4f}")
    val_recall_list.append(recall10)
    val_ndcg_list.append(ndcg10)
    epoch_list.append(ep)
    
    if recall10 > best_recall:
        best_recall = recall10
        torch.save(model.state_dict(), f"./pair3-llmesr_best_seed_freeze{seed}.pt")
        patience_cnt = 0
    else:
        patience_cnt += 1
        if patience_cnt >= args.patience:
            print("Early stop triggered")
            break

model.load_state_dict(torch.load(f"./pair3-llmesr_best_seed_freeze{seed}.pt", map_location=device))
test_recall, test_ndcg,test_detail = evaluate_seq(model, test_loader, num_item,source_num_item,item_bucket,item_mapper, topk=10, device=device,inter_users=inter_users)
log_dir = "./log"
os.makedirs(log_dir, exist_ok=True)
log_file = os.path.join(log_dir, "final_result.log")
with open(log_file, "a", encoding="utf-8") as f:
    f.write(f"seed={seed:2d}, alpha={args.alpha}, use_cross_att={getattr(args, 'use_cross_att', None)}, item_reg={args.item_reg}, Recall@10={test_recall:.4f}, NDCG@10={test_ndcg:.4f}\n")
save_path=f"./pair3-freeze_llmesr_best_seed{seed}.pkl"
if save_path is not None:
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, "wb") as f:
        pickle.dump(test_detail, f)
print(f"Test Recall@10={test_recall:.4f}, NDCG@10={test_ndcg:.4f}")