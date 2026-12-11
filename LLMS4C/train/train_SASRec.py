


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
from config_2 import get_args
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
g=torch.Generator().manual_seed(seed_split)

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


model = SASRec(num_user, num_item,device, args).to(device)

save_emb_path=args.item_sasrec_path
optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
best_recall = 0.0
patience_cnt = 0
# for epoch in range(args.epoch):
#     model.train()
#     total_epoch_loss = 0.0
#     for batch in tqdm(train_loader):
#         seq = torch.stack(batch["seq"]).long().to(device).T
#         pos = torch.LongTensor(batch["pos"]).to(device)
#         neg_candidates = torch.stack(batch["neg_candidates"]).long().to(device).T

#         B = seq.shape[0]
#         positions =torch.stack(batch["positions"]).long().to(device).T
#         loss = model(seq, pos, neg_candidates, positions)

#         optimizer.zero_grad()
#         loss.backward()
#         optimizer.step()
#         total_epoch_loss += loss.item()

#     print(f"Epoch {epoch}, loss: {total_epoch_loss / len(train_loader):.4f}")

#     val_recall, val_ndcg,_ = evaluate_seq(model, val_loader, num_item, item_bucket, item_mapper, topk=10, device=device,inter_users=inter_users)
#     print(f"[Epoch {epoch}] Val Recall@10:{val_recall:.4f} | Val NDCG@10:{val_ndcg:.4f}")
    
#     if val_recall > best_recall:
#         best_recall = val_recall
#         emb_weight = model.item_emb.weight.detach().cpu().numpy()
#         #padding=0
#         emb_weight[0, :] = 0.0
#         with open(save_emb_path, "wb") as f:
#             pickle.dump(emb_weight, f)
#         torch.save(model.state_dict(),f"./rat_sasrec_best_seed{seed}.pt")
#         patience_cnt=0
#     else:
#         patience_cnt += 1
#         if patience_cnt >= args.patience:
#             print("Early stop triggered")
#             break

print("Loading best checkpoint for test")
model.load_state_dict(torch.load(f"./pair1-rat_sasrec_best_seed{seed}.pt", map_location=device))
test_recall, test_ndcg,test_detail = evaluate_seq(model, test_loader, num_item,item_bucket,item_mapper, topk=10, device=device,inter_users=inter_users)
print(f"Test Recall@10={test_recall:.4f}, NDCG@10={test_ndcg:.4f}")

detail_path=f"pair1-sasrec_inpop-seed{seed}"
with open(detail_path, "wb") as f:
    pickle.dump(test_detail, f)
