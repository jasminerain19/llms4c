import pickle
import random
import math
import numpy as np

from collections import defaultdict, deque
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from dataset_process import build_seq_samples, SeqDataset
from data_processor import GiftCardDataProcessor, worker_init_fn, IDMapper
from config import get_args

import matplotlib.pyplot as plt
from collections import defaultdict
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
user_item_raw=meta_data['user_item_raw']
source_train_raw=meta_data['source_train_raw']
target_val_raw=meta_data['target_val_raw']
target_test_raw=meta_data['target_test_raw']
def load_detail(pkl_path):
    with open(pkl_path, "rb") as f:
        return pickle.load(f)

def get_hist_group(l):
    if l <= 3:
        return "<=3"
    elif 4 <= l <= 10:
        return "4–10"
    else:
        return ">10"

def get_src_cnt_group(cnt):
    if cnt <= 3:
        return "<=3"
    elif 4 <= cnt <= 10:
        return "4–10"
    else:
        return ">10"

def subgroup_stat_one_seed(detail, uid2_tgt_len, uid2_src_cnt, uid_pos2_ts, uid2_valtest_min_ts, inter_users):
    df = pd.DataFrame(detail)
    df = df[df["uid"].isin(inter_users)].copy()
    if len(df) == 0:
        return {}

    df["target_hist_len"] = df.apply(
        lambda r: uid_pos2_tgt_len.get((r["uid"], r["target_item"]), np.nan), axis=1
    )

    df["src_item_cnt"] = df.apply(
        lambda r: uid2_src_cnt.get((r["uid"], r["target_item"]), np.nan), axis=1
    )
    df["ts"] = df.apply(
        lambda r: uid_pos2_ts.get((r["uid"], r["target_item"]), np.inf), axis=1
    )
    df["cutoff_ts"] = df["uid"].map(uid2_valtest_min_ts)
    df = df.dropna(subset=["target_hist_len","src_item_cnt","cutoff_ts"])

    df["hist_group"] = df["target_hist_len"].apply(get_hist_group)
    df["src_cnt_group"] = df["src_item_cnt"].apply(get_src_cnt_group)

    out = {}
    for g in ["<=3", "4–10", ">10"]:
        sub = df[df["hist_group"] == g]
        out[f"hist_{g}_rec"] = sub["recall@10"].mean()
        out[f"hist_{g}_ndcg"] = sub["ndcg@10"].mean()
        out[f"hist_{g}_n"] = len(sub)
    for g in ["<=3", "4–10", ">10"]:
        sub = df[df["src_cnt_group"] == g]
        out[f"src_{g}_rec"] = sub["recall@10"].mean()
        out[f"src_{g}_ndcg"] = sub["ndcg@10"].mean()
        out[f"src_{g}_n"] = len(sub)
    df_before_cut = df[df["ts"] <= df["cutoff_ts"]].copy()
    if len(df_before_cut) == 0:
        out["earliest_rec"] = np.nan
        out["earliest_ndcg"] = np.nan
        out["earliest_n"] = 0
    else:
        
        out["earliest_rec"] = df_before_cut["recall@10"].mean()
        out["earliest_ndcg"] = df_before_cut["ndcg@10"].mean()
        out["earliest_n"] = len(df_before_cut)
    return out

if __name__ == "__main__":

    model_seed_paths = {
           "LLM-SA": [
            "./pair1-only_llm-seed42",
            "./pair1-only_llm-seed43",
            "./pair1-only_llm-seed44",
            "./pair1-only_llm-seed45",
            "./pair1-only_llm-seed46",
        ],
        "SASRec": [
            "./pair1-sasrec-seed42",
            "./pair1-sasrec-seed43",
            "./pair1-sasrec-seed44",
            "./pair1-sasrec-seed45",
            "./pair1-sasrec-seed46"
        ],
        "LLM-SA-Adapter": [
            "./pair1-only_adapter-seed42",
            "./pair1-only_adapter-seed43",
            "./pair1-only_adapter-seed44",
            "./pair1-only_adapter-seed45",
            "./pair1-only_adapter-seed46"
        ],
        "LLM-SA-UserOnly": [
            "./pair1-only_user-seed42",
            "./pair1-only_user-seed43",
            "./pair1-only_user-seed44",
            "./pair1-only_user-seed45",
            "./pair1-only_user-seed46"
        ],
        "LLM-S4C": [
            "./pair1-joint_train-seed42",
            "./pair1-joint_train-seed43",
            "./pair1-joint_train-seed44",
            "./pair1-joint_train-seed45",
            "./pair1-joint_train-seed46",
            "./pair1-joint_train-seed47",
            "./pair1-joint_train-seed48",
            "./pair1-joint_train-seed49",
            "./pair1-joint_train-seed50",
            "./pair1-joint_train-seed51",
        ],
        "LLM-SA-ShufItem": [
            "./pair1-shuffle_adapter-seed42",
            "./pair1-shuffle_adapter-seed43",
            "./pair1-shuffle_adapter-seed44",
            "./pair1-shuffle_adapter-seed45",
            "./pair1-shuffle_adapter-seed46"
        ],
        "LLM-SA-TargetOnly": [
            "./pair1-only_user_target-seed42",
            "./pair1-only_user_target-seed43",
            "./pair1-only_user_target-seed44",
            "./pair1-only_user_target-seed45",
            "./pair1-only_user_target-seed46"
        ],
        "LLM-SA-RandUser": [
            "./pair1-random_user-seed42",
            "./pair1-random_user-seed43",
            "./pair1-random_user-seed44",
            "./pair1-random_user-seed45",
            "./pair1-random_user-seed46"
        ],
        "LLM-S4C-ShufUser": [
            "./pair1-user_shuffle-seed42",
            "./pair1-user_shuffle-seed43",
            "./pair1-user_shuffle-seed44",
            "./pair1-user_shuffle-seed45",
            "./pair1-user_shuffle-seed46",
            "./pair1-user_shuffle-seed47",
            "./pair1-user_shuffle-seed48",
            "./pair1-user_shuffle-seed49",
            "./pair1-user_shuffle-seed50",
            "./pair1-user_shuffle-seed51"
        ],
        "LLM-S4C-TargetOnly": [
            "./pair1-only_target-seed42",
            "./pair1-only_target-seed43",
            "./pair1-only_target-seed44",
            "./pair1-only_target-seed45",
            "./pair1-only_target-seed46",
            "./pair1-only_target-seed47",
            "./pair1-only_target-seed48",
            "./pair1-only_target-seed49",
            "./pair1-only_target-seed50",
            "./pair1-only_target-seed51"
        ],
        "LLM-S4C-Target-WD": [
            "./pair1-weightdecay-seed42",
            "./pair1-weightdecay-seed43",
            "./pair1-weightdecay-seed44",
            "./pair1-weightdecay-seed45",
            "./pair1-weightdecay-seed46",
            "./pair1-weightdecay-seed47",
            "./pair1-weightdecay-seed48",
            "./pair1-weightdecay-seed49",
            "./pair1-weightdecay-seed50",
            "./pair1-weightdecay-seed51"
        ],
        "LLMESR": [
            "./pair1-llmesr-seed42",
            "./pair1-llmesr-seed43",
            "./pair1-llmesr-seed44",
            "./pair1-llmesr-seed45",
            "./pair1-llmesr-seed46"
        ],
        "LLM4CDSR": [
            "./pair1-llm4cdsr-seed42",
            "./pair1-llm4cdsr-seed43",
            "./pair1-llm4cdsr-seed44",
            "./pair1-llm4cdsr-seed45",
            "./pair1-llm4cdsr-seed46"
        ],
        "LLM4CDS-w/o Profile": [
            "./pair1-llm4cdsr-seed42-withoutprofile",
            "./pair1-llm4cdsr-seed43-withoutprofile",
            "./pair1-llm4cdsr-seed44-withoutprofile",
            "./pair1-llm4cdsr-seed45-withoutprofile",
            "./pair1-llm4cdsr-seed46-withoutprofile"
        ],
        "LLM4CDSR-TargetOnly": [
            "./pair1-llm4cdsr-stepallwithoutB-seed42",
            "./pair1-llm4cdsr-stepallwithoutB-seed43",
            "./pair1-llm4cdsr-stepallwithoutB-seed44",
            "./pair1-llm4cdsr-stepallwithoutB-seed45",
            "./pair1-llm4cdsr-stepallwithoutB-seed46"
        ],
        "LLM4CDSR-ShufUser": [
            "./pair1-llm4cdsr-another-seed42",
            "./pair1-llm4cdsr-another-seed43",
            "./pair1-llm4cdsr-another-seed44",
            "./pair1-llm4cdsr-another-seed45",
            "./pair1-llm4cdsr-another-seed46"
        ],
        "LLM4CDSR-NoSrc-at-Test": [
            "./pair1-llm4cdsr-evaluatewithoutB-seed42",
            "./pair1-llm4cdsr-evaluatewithoutB-seed43",
            "./pair1-llm4cdsr-evaluatewithoutB-seed44",
            "./pair1-llm4cdsr-evaluatewithoutB-seed45",
            "./pair1-llm4cdsr-evaluatewithoutB-seed46"
        ],
        "LLM4CDSR-AuxOnly": [
            "./pair1-llm4cdsr-noBseq-seed42",
            "./pair1-llm4cdsr-noBseq-seed43",
            "./pair1-llm4cdsr-noBseq-seed44",
            "./pair1-llm4cdsr-noBseq-seed45",
            "./pair1-llm4cdsr-noBseq-seed46"
        ],
    }
    uid_pos2_ts = {}
    for user, lines in user_item_raw.items():
        for line in lines:
            iid = line[0]
            ts = line[2]
            uid_pos2_ts[(user, iid)] = ts
    uid_pos2_tgt_len = {}
    uid2_src_cnt = defaultdict(int)
    for s in test_seq_samples:
        key = (s["uid"], item_mapper.decode(s["pos"]))
        uid_pos2_tgt_len[key] = len(s["seq"])
        time=uid_pos2_ts[key]
        for r in source_train_raw:
            user = r["reviewerID"]
            iid = r["asin"]
            bin_r = r["binary_rating"]
            t = r["unixReviewTime"]
            if user!=s["uid"]:
                continue
          
            if t<time and bin_r==1:
                if key not in uid2_src_cnt.keys():
                     uid2_src_cnt[key]=0
                uid2_src_cnt[key]+=1
        if key not in uid2_src_cnt.keys():
            uid2_src_cnt[key]=0       
                    
                    


    

    uid2_valtest_ts_list = defaultdict(list)
    for s in val_seq_samples:
        uid = s["uid"]
        iid = item_mapper.decode(s["pos"])
        t = uid_pos2_ts.get((uid, iid), np.inf)
        
    for s in test_seq_samples:
        uid = s["uid"]
        iid = item_mapper.decode(s["pos"])
        t = uid_pos2_ts.get((uid, iid), np.inf)
    for r in target_val_raw:
        u = r["reviewerID"]
        i = r["asin"]
        bin_r = r["binary_rating"]
        t = r["unixReviewTime"]
        uid2_valtest_ts_list[u].append(t)
    for r in target_test_raw:
        u = r["reviewerID"]
        i = r["asin"]
        bin_r = r["binary_rating"]
        t = r["unixReviewTime"]
        uid2_valtest_ts_list[u].append(t)
    uid2_valtest_min_ts = {}
    for uid, tlist in uid2_valtest_ts_list.items():
        uid2_valtest_min_ts[uid] = min(tlist)
    uid2_valtest_min_ts = dict(uid2_valtest_min_ts)

    all_result = []
    for mname, path_list in tqdm(model_seed_paths.items(), desc="Model"):
        seed_stats = []
        for p in path_list:
            det = load_detail(p)
            s = subgroup_stat_one_seed(det, uid_pos2_tgt_len, uid2_src_cnt, uid_pos2_ts, uid2_valtest_min_ts, inter_users)
            seed_stats.append(s)
        row = {"model": mname}
        keys = seed_stats[0].keys()
        for k in keys:
            arr = np.array([s[k] for s in seed_stats if k in s and not np.isnan(s[k])])
            row[f"{k}_mean"] = arr.mean()
            row[f"{k}_std"] = arr.std(ddof=1)
        all_result.append(row)

    fmt_rows = []
    group_info = [
        ("hist_<=3", "Target history ≤3"),
        ("hist_4–10", "Target history 4–10"),
        ("hist_>10", "Target history >10"),
        ("src_<=3", "Source item count ≤3"),
        ("src_4–10", "Source item count 4–10"),
        ("src_>10", "Source item count >10"),
        ("earliest", "Earliest evaluation interaction per user"),
    ]
    for mrow in all_result:
        line = {"model": mrow["model"]}
        for prefix, gname in group_info:
            r_mean = mrow[f"{prefix}_rec_mean"]
            r_std = mrow[f"{prefix}_rec_std"]
            n_mean = mrow[f"{prefix}_ndcg_mean"]
            n_std = mrow[f"{prefix}_ndcg_std"]
            line[gname] = f"{r_mean:.4f}±{r_std:.4f} | {n_mean:.4f}±{n_std:.4f}"
        fmt_rows.append(line)
    fmt_df = pd.DataFrame(fmt_rows)
    print("="*170)
    print(fmt_df.to_string(index=False))
    print("="*170)
    wide_df = pd.DataFrame(all_result)
    wide_df.to_csv("subgroup_wide.csv", index=False, encoding="utf-8-sig")
