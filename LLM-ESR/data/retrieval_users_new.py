

import os
import pickle
import numpy as np
import torch
import pandas as pd
from collections import defaultdict
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib.pyplot as plt
import random
from config2 import get_args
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
source_user_item_raw=meta_data["source_user_item_raw"]

user_item_raw=meta_data["user_item_raw"]
source_title=meta_data["source_title"]
metatitle=meta_data["metatitle"]
source_metadata=meta_data["source_metadata"]
metadata=meta_data["metadata"]
target_train_raw=meta_data["target_train_raw"]
user_mapper= meta_data["user_mapper"]

with open("usr_emb_np.pkl", "rb") as f:
    user_emb = pickle.load(f)
sim_metric = "cos"
topk = 100
#
if sim_metric == "sin":
    score_matrix = np.dot(user_emb, user_emb.T)
elif sim_metric == "cos":
    score_matrix = cosine_similarity(user_emb, user_emb)
rank_matrix = np.argsort(-score_matrix, axis=-1)    # user id starts from 0

final_rank_matrix = rank_matrix[:, 1:]
final_rank_matrix = final_rank_matrix[:, :topk]

seq_len = {}
usernum, itemnum = 0, 0
user_history=defaultdict(list)
for rev in target_train_raw:  # use a dict to save all seqeuces of each user
    u=rev['reviewerID']
    i = rev["asin"]
    user_history[u].append(i)
    

for user, seq in user_history.items():
    seq_len[user]=len(seq)
sim_user_len = []

# for uid in all_user_mapper.str2id.keys():
#     if uid in seq_len.keys():
#         internal_id = all_user_mapper.str2id[uid]
#         sim_user_list=final_rank_matrix[internal_id]
        
#         avg_len = 0
#         for sim_user in sim_user_list:
#             sim_user_str=all_user_mapper.id2str[sim_user]
#             avg_len += seq_len[sim_user_str] / topk
#         sim_user_len.append(avg_len)
# sim_users = []
# for sim_user_list in final_rank_matrix:
#     sim_users.append(np.random.choice(sim_user_list, 1)[0])
## Save llm embedding based similar users
pickle.dump(final_rank_matrix, open("sim_user_100.pkl", "wb"))