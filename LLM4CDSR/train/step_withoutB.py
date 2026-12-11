import json
import pickle
import random
import math
import numpy as np
from dataset_process_withoutB import CDSRSeq2SeqDataset, CDSREvalSeq2SeqDataset,CDSRRegSeq2SeqDatasetUser
from data_processor import GiftCardDataProcessor, worker_init_fn, IDMapper
from collections import defaultdict, deque
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from LLMCDSR import LLM4CDSR
from config import get_args
from evaluate_metrics import ndcg_at_k,evaluate_seq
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
step_log_list=[]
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
all_user_mapper= meta_data["all_user_mapper"]
item_num_dict = {
    "0": num_item,  # A域
    "1": source_num_item
}
max_len = args.max_len


train_ds = CDSRRegSeq2SeqDatasetUser(args,item_mapper,source_item_mapper, target_train_raw, source_train_raw, item_num_dict, max_len, neg_num=1)
val_ds = CDSREvalSeq2SeqDataset(
    args=args,
    item_mapper=item_mapper,
    source_item_mapper=source_item_mapper,
    target_val_raw=target_val_raw,
    val_raw=[],
    target_train_raw=target_train_raw, 
    source_train_raw=source_train_raw,
    item_num_dict=item_num_dict,
    max_len=max_len,
    pkl_path=args.target_val_path,
    source_pkl_path=args.source_val_path,
    neg_num=99
)
test_ds = CDSREvalSeq2SeqDataset(
    args=args,
    item_mapper=item_mapper,
    source_item_mapper=source_item_mapper,
    target_val_raw=target_test_raw,
    #和之前的逻辑对齐，测试集加了验证集的数据
    val_raw=target_val_raw,
    target_train_raw=target_train_raw, 
    source_train_raw=source_train_raw,
    item_num_dict=item_num_dict,
    max_len=max_len,
    pkl_path=args.target_test_path,
    source_pkl_path=None,
    neg_num=99
)
# Dataloader示例

train_loader = DataLoader(train_ds, batch_size=args.batch_size, num_workers=0,worker_init_fn=worker_init_fn,shuffle=True,generator=g)
val_loader = DataLoader(val_ds, batch_size=args.batch_size, num_workers=0,worker_init_fn=worker_init_fn,shuffle=False)
test_loader = DataLoader(test_ds, batch_size=args.batch_size,num_workers=0,worker_init_fn=worker_init_fn,shuffle=False)




seed=args.seed
set_seed(seed)
torch.autograd.set_detect_anomaly(True, check_nan=False)
num_user = len(all_user_mapper.str2id)
model = LLM4CDSR(user_num=num_user, item_num_dict=item_num_dict, device=device, args=args).to(device)
opt = torch.optim.Adam(model.parameters(), lr=args.lr)

best_recall = 0.0
patience_cnt = 0
print(model.item_emb_llm.weight.requires_grad)
# for ep in range(args.epoch):
max_steps=4400
count_step=0
batch_num=0
val_interval=44
stop_flag = False
ep=0
patience_threshold=880
# while  count_step<=max_steps and not stop_flag:
#     model.train()
#     total_loss = 0.0
#     total_reg_loss=0.0
#     total_usesr_loss=0.0
#     total_initial_loss=0.0
#     ep+=1
#     pbar = tqdm(train_loader, desc=f"Epoch {ep}")
#     batch_num=0
#     for batch in pbar:
    
#         seq = torch.stack(batch["seq"]).long().to(device)
#         seq = seq.T
#         pos = torch.stack(batch["pos"]).long().to(device)
#         pos=pos.T
#         neg = torch.stack(batch["neg"]).long().to(device)
#         neg = neg.T
#         positions = torch.stack(batch["positions"]).long().to(device).T

#         # Domain A 
#         seqA = torch.stack(batch["seqA"]).long().to(device)
#         seqA = seqA.T
#         posA = torch.stack(batch["posA"]).long().to(device)
#         posA=posA.T
#         negA = torch.stack(batch["negA"]).long().to(device)
#         negA = negA.T
#         positionsA = torch.stack(batch["positionsA"]).long().to(device).T

#         # Domain B 
#         seqB = torch.stack(batch["seqB"]).long().to(device)
#         seqB = seqB.T
#         posB = torch.stack(batch["posB"]).long().to(device)

#         posB=posB.T
#         negB = torch.stack(batch["negB"]).long().to(device)
#         negB = negB.T
#         positionsB = torch.stack(batch["positionsB"]).long().to(device).T
       
#         target_domain = torch.LongTensor(batch["target_domain"]).to(device)
#         domain_mask = torch.stack(batch["mask"]).long().to(device)
#         domain_mask=domain_mask.T
#         reg_A = torch.LongTensor(batch["reg_A"]).to(device)
#         reg_B = torch.LongTensor(batch["reg_B"]).to(device)
#         raw_uid_list =batch["uid"]
#         user_id_np = np.array([all_user_mapper.str2id[ruid] for ruid in raw_uid_list])
#         user_id = torch.from_numpy(user_id_np).long().to(device)
#         loss,reg_loss,user_loss,initial_loss = model(
#             seq=seq, pos=pos, neg=neg, positions=positions,
#             seqA=seqA, posA=posA, negA=negA, positionsA=positionsA,
#             seqB=seqB, posB=posB, negB=negB, positionsB=positionsB,
#             target_domain=target_domain,
#             domain_mask=domain_mask,
#             reg_A=reg_A,
#             reg_B=reg_B,
#             user_id=user_id
#         )
        
#         opt.zero_grad()
#         loss.backward()
#         opt.step()
#         count_step+=1
#         batch_num+=1
#         total_loss += loss.item()
#         total_reg_loss+=reg_loss.item()
#         total_usesr_loss+=user_loss.item()
#         total_initial_loss+=initial_loss.item()


#         if count_step % val_interval == 0:
#             model.eval()
#             with torch.no_grad():
#                 recall10, ndcg10,_ = evaluate_seq(model, val_loader, num_item,source_num_item,item_bucket,item_mapper, topk=10, device=device,inter_users=inter_users)
#             print(f"[Step {count_step}] Val Recall@10={recall10:.4f}, NDCG@10={ndcg10:.4f}")
#             val_recall_list.append(recall10)
#             val_ndcg_list.append(ndcg10)
#             step_log_list.append(count_step)
    
#             if recall10 > best_recall:
#                 best_recall = recall10
#                 torch.save(model.state_dict(), f"./llm4cdsr_best_seed_step_withoutB{seed}.pt")
#                 patience_cnt = 0
#             else:
#                 patience_cnt += val_interval
#                 if patience_cnt >= patience_threshold:
#                     print(f"Early stop triggered at step {count_step}, patience={patience_cnt}")
#                     stop_flag = True
#                     break
#             model.train()
    

    
    

model.load_state_dict(torch.load(f"./llm4cdsr_best_seed_step_withoutB{seed}.pt", map_location=device))
test_recall, test_ndcg,test_detail = evaluate_seq(model, test_loader, num_item,source_num_item,item_bucket,item_mapper, topk=10, device=device,inter_users=inter_users)
print(f"Test Recall@10={test_recall:.4f}, NDCG@10={test_ndcg:.4f}")
# log_str = f"seed{seed},Test Recall@10={test_recall:.4f}, NDCG@10={test_ndcg:.4f}"
# with open("result_log_withoutB.txt", "a", encoding="utf-8") as f:
#     f.write(log_str + "\n")
detail_path=f"pair1-llm4cdsr-stepallwithoutB_invpop-seed{seed}"
with open(detail_path, "wb") as f:
    pickle.dump(test_detail, f)