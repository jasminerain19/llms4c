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
from model_user_item_target import LLMEmbSASRec
from config_2 import get_args
from evaluate_metrics_user import ndcg_at_k,evaluate_seq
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
srs_item_emb = pickle.load(open(args.source_item_sasrec_path, "rb"))
llm_item_emb = pickle.load(open(args.llm_path_pca_source_share, "rb"))
target_srs_item_emb = pickle.load(open(args.item_sasrec_path, "rb"))
target_llm_item_emb = pickle.load(open(args.llm_path_pca_share, "rb"))
weight_decay=1e-4
model = LLMEmbSASRec(inter_users,num_user, num_item,source_num_user,source_num_item,device,srs_item_emb,target_srs_item_emb,llm_item_emb,target_llm_item_emb,args).to(device)
param_groups = [
    {
        "params": [p for n, p in model.named_parameters() 
                   if "share_user_emb" in n and p.requires_grad],
        "weight_decay": weight_decay, 
    },
    {
        "params": [p for n, p in model.named_parameters() 
                   if "share_user_emb" not in n and p.requires_grad],
        "weight_decay": 0.0,
    }
]
opt = torch.optim.Adam(param_groups, lr=args.lr)


# best_recall = 0.0
# patience_cnt = 0

# for ep in range(args.epoch):
#     model.train()
#     total_loss = 0.0
#     total_srs = 0.0
#     total_align =0.0
#     source_total_loss = 0.0
#     source_total_srs = 0.0
#     source_total_align =0.0
    
#     pbar = tqdm(train_loader, desc=f"Epoch {ep}")
    
#     train_src_iter = iter(source_train_loader)
#     for batch in pbar:
#         #seq是历史
#         try:
#             batch_src = next(train_src_iter)
#         except StopIteration:
#             train_src_iter = iter(source_train_loader)
#             batch_src = next(train_src_iter)
       
#         # uid= batch['uid']
#         seq = torch.stack(batch["seq"]).long().to(device)
#         seq=seq.T
#         pos = torch.LongTensor(batch["pos"]).to(device)
#         # yi经采样的负样本
#         neg = torch.stack(batch["neg_candidates"]).long().to(device)
#         neg=neg.T
#         suid= batch_src['uid']
#         uid= batch['uid']

#         #
#         positions =torch.stack(batch["positions"]).long().to(device).T
#         #=================================source domain======================================
#         source_seq = torch.stack(batch_src["seq"]).long().to(device)
#         source_seq=source_seq.T
#         source_pos = torch.LongTensor(batch_src["pos"]).to(device)
#         # yi经采样的负样本
#         source_neg = torch.stack(batch_src["neg_candidates"]).long().to(device)
#         source_neg=source_neg.T

#         #
#         source_positions =torch.stack(batch_src["positions"]).long().to(device).T
#         loss_total, loss_srs, loss_align,source_loss_total, source_loss_srs, source_loss_align= model(uid,suid,seq, pos, neg, positions,source_seq, source_pos, source_neg, source_positions)
#         lambda_src=args.lambda_src
#         loss_all=loss_total+lambda_src*source_loss_total
      
        
#         opt.zero_grad()
#         loss_all.backward()

#         opt.step()
#         total_loss += loss_total.item()
#         total_srs += loss_srs.item()
#         if isinstance(loss_align, torch.Tensor):
#             total_align += loss_align.item()
#         source_total_loss += source_loss_total.item()
#         source_total_srs += source_loss_srs.item()
#         if isinstance(source_loss_align, torch.Tensor):
#             source_total_align += source_loss_align.item()

#         pbar.set_postfix({"loss":loss_total.item(), "srs":loss_srs.item()})
        
#     avg_loss = total_loss / len(train_loader)
#     avg_srs = total_srs / len(train_loader)
#     avg_align = total_align / len(train_loader)
#     source_avg_loss = source_total_loss / len(source_train_loader)
#     source_avg_srs = source_total_srs / len(source_train_loader)
#     source_avg_align = source_total_align / len(source_train_loader)
    

    
#     print(f"Epoch {ep:03d} | avg_loss={avg_loss:.4f} | srs_loss={avg_srs:.4f} | align_loss={avg_align:.4f} |  source_avg_loss={source_avg_loss:.4f} | source_srs_loss={source_avg_srs:.4f} | source_align_loss={source_avg_align:.4f} ")
    
#     recall10, ndcg10,_ = evaluate_seq(model, val_loader, num_item,item_bucket,item_mapper, topk=10, device=device,is_Target=True,inter_users=inter_users)
#     with torch.no_grad():
#         emb_weight = model.share_user_emb.weight
#         l2_norm = torch.norm(emb_weight, p=2, dim=-1) 
#         l2_norm_valid = l2_norm[1:] 
#         norm_mean = l2_norm_valid.mean().item()
#         norm_mean_list.append(norm_mean)
#     print(f"Val Recall@10={recall10:.4f}, NDCG@10={ndcg10:.4f}")
#     val_recall_list.append(recall10)
#     val_ndcg_list.append(ndcg10)
#     epoch_list.append(ep)
    
#     if recall10 > best_recall:
#         best_recall = recall10
#         torch.save(model.state_dict(), f"./pair2-rat_sasrecplus_lambdasrc{args.lambda_src}best_user_onlytarget_seed{seed}.pt")
#         patience_cnt = 0
#     else:
#         patience_cnt += 1
#         if patience_cnt >= args.patience:
#             print("Early stop triggered")
#             break


model.load_state_dict(torch.load(f"./rat_sasrecplus_best_user_onlytarget_weight_decay_seed{seed}.pt", map_location=device))

test_recall, test_ndcg,test_detail = evaluate_seq(model, test_loader, num_item,item_bucket,item_mapper, topk=10, device=device,is_Target=True,inter_users=inter_users)
print(f"Test Recall@10={test_recall:.4f}, NDCG@10={test_ndcg:.4f}")
detail_path=f"pair1-weight_decay_inpop-seed{seed}"
with open(detail_path, "wb") as f:
    pickle.dump(test_detail, f)

# plt.figure(figsize=(8,5))
# plt.plot(epoch_list, val_recall_list, marker='o', label='Recall@10')
# plt.plot(epoch_list, val_ndcg_list, marker='s', label='NDCG@10')
# plt.xlabel("Epoch")
# plt.ylabel("Metric")
# plt.title("Validation Metrics Curve")
# plt.legend()
# plt.grid(alpha=0.3)
# plt.tight_layout()
# plt.savefig(f"./train_user_only_target_val_curve_seed{seed}.png", dpi=300)
# plt.close()
# plt.figure(figsize=(8,5))
# plt.plot(epoch_list, norm_mean_list, marker='o', color='#6886b0', label='Avg L2 Norm of Shared User Emb')
# plt.xlabel("Epoch")
# plt.ylabel("Average L2 Norm")
# plt.title("Shared User Embedding Norm Curve")
# plt.legend()
# plt.grid(alpha=0.3)
# plt.tight_layout()
# plt.savefig(f"./shared_emb_norm_curve_seed{seed}.png", dpi=300)
# plt.close()