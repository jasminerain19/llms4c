

from evaluate_metrics import ndcg_at_k,evaluate_seq
from model_only_adapter import SASRec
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
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

g_source=torch.Generator().manual_seed(seed_split)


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
source_train_loader = DataLoader(source_train_ds, batch_size=args.batch_size,num_workers=8,pin_memory=True,prefetch_factor=2,worker_init_fn=worker_init_fn,shuffle=True,generator=g_source)
source_val_loader = DataLoader(source_val_ds, batch_size=args.batch_size, num_workers=8,pin_memory=True,prefetch_factor=2,worker_init_fn=worker_init_fn,shuffle=False)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)


seed=args.seed
set_seed(seed)

model = SASRec(source_num_user, source_num_item,device, args).to(device)

save_emb_path=args.source_item_sasrec_path
optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
best_recall = 0.0
patience_cnt = 0
for epoch in range(args.epoch):
    model.train()
    total_epoch_loss = 0.0
    for batch in tqdm(source_train_loader):
        seq = torch.stack(batch["seq"]).long().to(device).T
        pos = torch.LongTensor(batch["pos"]).to(device)
        neg_candidates = torch.stack(batch["neg_candidates"]).long().to(device).T

        B = seq.shape[0]
        positions =torch.stack(batch["positions"]).long().to(device).T
        loss = model(seq, pos, neg_candidates, positions)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_epoch_loss += loss.item()

    print(f"Epoch {epoch}, loss: {total_epoch_loss / len(source_train_loader):.4f}")

    val_recall, val_ndcg,_ = evaluate_seq(model, source_val_loader, source_num_item, None, source_item_mapper, topk=10, device=device,inter_users=inter_users)
    print(f"[Epoch {epoch}] Val Recall@10:{val_recall:.4f} | Val NDCG@10:{val_ndcg:.4f}")
    
    if val_recall > best_recall:
        best_recall = val_recall
        emb_weight = model.item_emb.weight.detach().cpu().numpy()
        #padding=0
        emb_weight[0, :] = 0.0
        with open(save_emb_path, "wb") as f:
            pickle.dump(emb_weight, f)
     
        #all_users
        
        patience_cnt=0
    else:
        patience_cnt += 1
        if patience_cnt >= args.patience:
            print("Early stop triggered")
            break

