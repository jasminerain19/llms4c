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
from source_model_llm import LLMEmbSASRec
from config import get_args
from evaluate_metrics import ndcg_at_k,evaluate_seq
args = get_args()
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
save_path=args.dataset_meta_path
with open(save_path, "rb") as f:
    meta_data = pickle.load(f)
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)

seed_split=args.split_seed
set_seed(seed_split)
g = torch.Generator().manual_seed(seed_split)
g_source=torch.Generator().manual_seed(seed_split)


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

torch.autograd.set_detect_anomaly(True, check_nan=False)
model = LLMEmbSASRec(source_num_user, source_num_item,device, args).to(device)
opt = torch.optim.Adam(model.parameters(), lr=args.lr)


best_recall = 0.0
patience_cnt = 0

for ep in range(args.epoch):
    model.train()
    total_loss = 0.0
    total_srs = 0.0
    total_align =0.0
   
   
    pbar = tqdm(source_train_loader, desc=f"Epoch {ep}")
    
    for batch in pbar:
        #seq是历史
        
       
        # uid= batch['uid']
        seq = torch.stack(batch["seq"]).long().to(device)
        seq=seq.T
        pos = torch.LongTensor(batch["pos"]).to(device)
        # yi经采样的负样本
        neg = torch.stack(batch["neg_candidates"]).long().to(device)
        neg=neg.T
       

        #
        positions =torch.stack(batch["positions"]).long().to(device).T
        #=================================source domain======================================
        

        #
        loss_total, loss_srs, loss_align= model(seq, pos, neg, positions)
 
        loss_all=loss_total
      
        
        opt.zero_grad()
        loss_all.backward()

        opt.step()
        total_loss += loss_total.item()
        total_srs += loss_srs.item()
        if isinstance(loss_align, torch.Tensor):
            total_align += loss_align.item()
        
        pbar.set_postfix({"loss":loss_total.item(), "srs":loss_srs.item()})
        
    avg_loss = total_loss / len(train_loader)
    avg_srs = total_srs / len(train_loader)
    avg_align = total_align / len(train_loader)
   
    print(f"Epoch {ep:03d} | avg_loss={avg_loss:.4f} | srs_loss={avg_srs:.4f} | align_loss={avg_align:.4f} ")

    recall10, ndcg10 = evaluate_seq(model, source_val_loader, source_num_item,None,source_item_mapper, topk=10, device=device)
    print(f"Val Recall@10={recall10:.4f}, NDCG@10={ndcg10:.4f}")

    if recall10 > best_recall:
        best_recall = recall10
        torch.save(model.state_dict(), f"./rat_source_sasrecplus_best_seed{seed}_llm_only.pt")
        patience_cnt = 0
    else:
        patience_cnt += 1
        if patience_cnt >= args.patience:
            print("Early stop triggered")
            break


model.load_state_dict(torch.load(f"./rat_source_sasrecplus_best_seed{seed}_llm_only.pt", map_location=device))


model.eval()
user_emb_dict = {}
hidden_dim = args.hidden_size

with torch.no_grad():
    for uid in tqdm(source_user_item_raw, desc="extract user emb"):
        if uid not in source_train_user_item_raw.keys():
            user_emb_dict[uid] = np.zeros(hidden_dim, dtype=np.float32)
            continue
        hist_list = [ (source_item_mapper.encode(iid), ts) for (iid, r, ts) in source_train_user_item_raw[uid] if r == 1]
        hist_list.sort(key=lambda x:x[1])
        hist_iid = [x[0] for x in hist_list]
        
        if len(hist_iid) == 0:
            user_emb_dict[uid] = np.zeros(hidden_dim, dtype=np.float32)
            continue
        seq = hist_iid[-args.max_len:]
        pad_num = args.max_len - len(seq)
        seq_pad = [0] * pad_num + seq
        pos_pad = [0] * pad_num + list(range(1, len(seq)+1))

        seq_t = torch.LongTensor([seq_pad]).to(device)
        pos_t = torch.LongTensor([pos_pad]).to(device)

        feat = model.log2feats(seq_t, pos_t)   # [1, max_len, D]
        vec = feat[0, -1, :].detach().cpu().numpy()
        user_emb_dict[uid] = vec
save_emb_path_user=args.source_llm_origin_path
# 保存全部用户嵌入
with open(save_emb_path_user, "wb") as f:
    pickle.dump(user_emb_dict, f)
print(len(user_emb_dict))
sample_uid = random.choice(list(user_emb_dict.keys()))
sample_vec = user_emb_dict[sample_uid]
print(f"sample vec: {sample_vec}")