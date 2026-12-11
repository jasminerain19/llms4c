# %%
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent.parent))
import os
import pickle
import numpy as np
import json
from tqdm import tqdm
import copy
import matplotlib.pyplot as plt
import random
import torch
import torch.nn as nn
import torch.nn.functional as F

from config_time import get_args
from transformers import AutoTokenizer, AutoModelForCausalLM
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
source_user_item_raw=meta_data["source_user_item_raw"]

user_item_raw=meta_data["user_item_raw"]
source_title=meta_data["source_title"]
metatitle=meta_data["metatitle"]
source_metadata=meta_data["source_metadata"]
metadata=meta_data["metadata"]
all_user_mapper= meta_data["all_user_mapper"]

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

MODEL_PATH =args.save_llm_path
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, padding_side="left")
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.float16,
    device_map="auto"
)
model.gradient_checkpointing_enable()
model.eval()


@torch.no_grad()
def text2emb_batch(text_list, batch_size=8):
    embs = []
    for start in range(0, len(text_list), batch_size):
        batch_text = text_list[start:start+batch_size]
        inputs = tokenizer(batch_text, return_tensors="pt", truncation=True, max_length=512, padding=True).to(device)
        outputs = model(**inputs, output_hidden_states=True)
        hidden = outputs.hidden_states[-1]
        emb = hidden.mean(dim=1)
        emb = torch.nn.functional.normalize(emb, p=2, dim=-1)
        embs.append(emb.cpu().numpy())
    return np.concatenate(embs, axis=0)







#--seed=43 --save_llm_origin_path "save_item_seed43_movie_and_cd.pkl" --save_llm_origin_source_path "save_source_item_seed43_movie_and_cd.pkl"

N_cluster = 10

raw_llm_emb = pickle.load(open(args.save_llm_origin_path, "rb"))

llm_emb_A = raw_llm_emb[1:]

source_raw_llm_emb = pickle.load(open(args.save_llm_origin_source_path, "rb"))

llm_emb_B = source_raw_llm_emb[1:]
llm_emb = np.concatenate([llm_emb_A, llm_emb_B])

# %%
# inter_seq, domain_seq = pickle.load(open('./handled/%s.pkl' % inter_file, 'rb'))
# id_map = json.load(open("./handled/id_map.json"))
# item_num_dict = id_map["item_dict"]["item_count"]

item_num_dict = {"0": num_item, "1": source_num_item}


from sklearn.datasets import make_classification
from sklearn.cluster import KMeans
model_kmeans = KMeans(n_clusters=N_cluster,random_state=seed)
model_kmeans.fit(llm_emb)
# %%
yhat = model_kmeans.predict(llm_emb)
clusters = np.unique(yhat)
cluster_index = []
for cluster in clusters:
    cluster_index.append(np.where(yhat == cluster)[0])
# %%
assert len(np.unique(np.concatenate(cluster_index))) == item_num_dict["0"]+item_num_dict["1"]
# %%
cluster_map = {}
for cluster_id, index_list in enumerate(cluster_index):
    for item_id in index_list:
        cluster_map[item_id+1] = cluster_id
# %%
min(cluster_map.keys()), max(cluster_map.keys())
# %% [markdown]
# ### Partition the sequence
# %%
user_inter = defaultdict(list)
for sample in tqdm(train_seq_samples, desc="collect target pos"):
    uid = sample["uid"]
    pos_iid = sample["pos"]
 
    user_inter[uid].append(pos_iid) 

for sample in tqdm(source_train_seq_samples, desc="collect source pos"):
    uid = sample["uid"]
    pos_iid = sample["pos"]
   
    user_inter[uid].append(pos_iid+num_item) 
partitioned_user_inter = {}
for user, inter in user_inter.items():
    partition_inter = [[] for _ in range(N_cluster)]
    for item_id in inter:
        partition_inter[cluster_map[item_id]].append(item_id)
    partitioned_user_inter[user] = partition_inter
# %%
partition_len_list = []
for partition_inter in partitioned_user_inter.values():
    for inter_list in partition_inter:
        if len(inter_list) > 0:
            partition_len_list.append(len(inter_list))
# %%
np.mean(partition_len_list)
# %%
plt.hist(partition_len_list)
# %%


# %% [markdown]
# ### Generate User Profile
prompt_template = {
    "summarizer": "Assume you are an consumer and there are preference demonstrations from several aspects are as follows:\n {}. \n\n Please illustrate your preference with less than 100 words",
    "analyzer": "Assume you are a consumer who is shopping online. You have shown interests in following commdities:\n {}. \n\n The commodities are segmented by '\n'. \n\n Please conclude it not beyond 50 words. Do not only evaluate one specfic commodity but illustrate the interests overall."
}

title_A = []
for iid in range(1, num_item+1):
    raw_id = item_mapper.decode(iid)
    title_A.append(metatitle[raw_id])


title_B = []
for source_iid in range(1, source_num_item+1):
    raw_id = source_item_mapper.decode(source_iid)
    title_B.append(source_title[raw_id])

title_list = title_A + title_B



# # %%
# if os.path.exists("./user_profile.pkl"):
#     user_profile = pickle.load(open("./user_profile.pkl", "rb"))
# else:
#     user_profile = {}

# while 1:
#     try:
#         for i, (user, partition_inter) in enumerate(tqdm(partitioned_user_inter.items())):
#             if user in user_profile.keys():
#                 continue
#             partition_pref = []
#             for meta_inter in partition_inter:
#                 if len(meta_inter) > 0:
#                     if len(meta_inter) > 15:
#                         temp_meta_inter = meta_inter[-15:]
#                     else:
#                         temp_meta_inter = meta_inter
#                     inter_str = ""
#                     for item_id in temp_meta_inter:
#                         if 1 <= item_id <= num_item:
#                             emb_idx = item_id - 1
#                         else:
#                             emb_idx = item_id - 1
#                         title = title_list[emb_idx]
#                         inter_str = inter_str + title + " \n"
#                     pref_prompt = copy.deepcopy(prompt_template["analyzer"])
#                     pref_prompt = pref_prompt.format(inter_str)
#                     pref, _ = get_response(pref_prompt)
#                     partition_pref.append(pref)
#             all_pref = ""
#             for meta_pref in partition_pref:
#                 all_pref = all_pref + meta_pref + " \n"
#             summary_prompt = copy.deepcopy(prompt_template["summarizer"])
#             summary_prompt = summary_prompt.format(all_pref)
#             summary, _ = get_response(summary_prompt)
#             user_profile[user] = summary
#             if i % 100 == 0:
#                 with open("./user_profile.pkl", "wb") as f:
#                     pickle.dump(user_profile, f)
#     except Exception as e:
#         print("error:", e)
#         with open("./user_profile.pkl", "wb") as f:
#             pickle.dump(user_profile, f)
#     if len(user_profile) == len(partitioned_user_inter):
#         break

# # 生成user embedding
# user_emb = {}
# # %%
# while 1:
#     try:
#         for key, value in tqdm(user_profile.items()):
#             if key not in user_emb.keys():
#                 user_emb[key] = get_embedding(value)
#     except Exception as e:
#         print(e)
#         continue
#     if len(user_emb) == len(user_profile):
#         break
# # %%
# len(user_emb)
# # %%
# emb_list = []
# for key, value in tqdm(user_emb.items()):
#     emb_list.append(value)
# emb_list = np.array(emb_list)
# pickle.dump(emb_list, open("./usr_profile_emb.pkl", "wb"))
@torch.no_grad()
def get_response_batch(prompt_list, batch_size=4):
    all_responses = []
    if len(prompt_list)==0:
        return all_responses
    for start_idx in range(0, len(prompt_list), batch_size):
        batch_prompts = prompt_list[start_idx: start_idx + batch_size]
        valid_prompts = []
        valid_mask = []
        for p in batch_prompts:
            if p is not None and len(p.strip())>0:
                valid_prompts.append(p)
                valid_mask.append(True)
            else:
                valid_mask.append(False)
        if len(valid_prompts)==0:
            all_responses.extend([""]*len(batch_prompts))
            continue

        # apply chat template
        batch_messages = [[{"role":"user", "content":p}] for p in valid_prompts]
        batch_texts = [tokenizer.apply_chat_template(msg, tokenize=False, add_generation_prompt=True) for msg in batch_messages]
        inputs = tokenizer(batch_texts, return_tensors="pt", truncation=True, max_length=1024, padding=True).to(device)
        outputs = model.generate(
            **inputs,
            max_new_tokens=128,
            top_p=1.0,
            do_sample=False
        )
        batch_resps = []
        for idx in range(len(batch_texts)):
            input_len = inputs['input_ids'][idx].size(0)
            out_tokens = outputs[idx][input_len:]
            resp = tokenizer.decode(out_tokens, skip_special_tokens=True)
            batch_resps.append(resp)
        ptr = 0
        for flag in valid_mask:
            if flag:
                all_responses.append(batch_resps[ptr])
                ptr +=1
            else:
                all_responses.append("")
        # del inputs, outputs
        # torch.cuda.empty_cache()
    return all_responses
batch_size =16
if os.path.exists(f"./user_profile_time.pkl"):
    user_profile = pickle.load(open(f"./user_profile_time.pkl", "rb"))
else:
    user_profile = {}

total_users = len(partitioned_user_inter)
pbar = tqdm(total=total_users, desc="Generate user profile")
pbar.update(len(user_profile)) 

while 1:
    try:
    
        todo_users = []
        todo_meta = []  
        for user, partition_inter in partitioned_user_inter.items():
            if user in user_profile.keys():
                continue
            
            group_prompts = []
            for meta_inter in partition_inter:
                if len(meta_inter) > 0:
                    if len(meta_inter) > 15:
                        temp_meta_inter = meta_inter[-15:]
                    else:
                        temp_meta_inter = meta_inter
                    inter_str = ""
                    for item_id in temp_meta_inter:
                        emb_idx = item_id - 1
                        title = title_list[emb_idx]
                        inter_str = inter_str + title + " \n"
                    pref_prompt = prompt_template["analyzer"].format(inter_str)
                    group_prompts.append(pref_prompt)
            if len(group_prompts) > 0:
                todo_users.append(user)
                todo_meta.append({
                    "group_prompts": group_prompts
                })
            else:
                user_profile[user] = ""
                pbar.update(1)

            if len(todo_users) >= batch_size:
                flat_prompts = []
                for meta in todo_meta:
                    flat_prompts.extend(meta["group_prompts"])
                flat_resps = get_response_batch(flat_prompts, batch_size=batch_size)
                total_group_prompt_num = sum(len(m["group_prompts"]) for m in todo_meta)
                if len(flat_resps) != total_group_prompt_num:
                    raise RuntimeError(f"expect {total_group_prompt_num}, got {len(flat_resps)}")

                ptr = 0
                for user_idx, user in enumerate(todo_users):
                    meta = todo_meta[user_idx]
                    n_group = len(meta["group_prompts"])
                    group_resps = flat_resps[ptr:ptr+n_group]
                    ptr += n_group
                    all_pref = "\n".join(group_resps)
                    
                    summary_prompt = copy.deepcopy(prompt_template["summarizer"]).format(all_pref)
                    meta["summary_prompt"] = summary_prompt
                                      
                summary_prompts = [meta["summary_prompt"] for meta in todo_meta]
                
                summary_resps = get_response_batch(summary_prompts, batch_size=batch_size)
                if len(summary_resps) != len(todo_users):
                    raise RuntimeError(f"summary prompt not match")

                for user_idx, user in enumerate(todo_users):
                    user_profile[user] = summary_resps[user_idx]
                    pbar.update(1) 

                with open(f"./user_profile_time.pkl", "wb") as f:
                    pickle.dump(user_profile, f)

                todo_users = []
                todo_meta = []
       
        if len(todo_users)>0:
            flat_prompts = []
            for meta in todo_meta:
                flat_prompts.extend(meta["group_prompts"])
            flat_resps = get_response_batch(flat_prompts, batch_size=batch_size)
            total_group_prompt_num = sum(len(m["group_prompts"]) for m in todo_meta)
            if len(flat_resps) != total_group_prompt_num:
                raise RuntimeError(f"expect {total_group_prompt_num}, got {len(flat_resps)}")
            ptr = 0
            for user_idx, user in enumerate(todo_users):
                meta = todo_meta[user_idx]
                n_group = len(meta["group_prompts"])
                group_resps = flat_resps[ptr:ptr+n_group]
                ptr += n_group
                all_pref = "\n".join(group_resps)
                summary_prompt = copy.deepcopy(prompt_template["summarizer"]).format(all_pref)
                meta["summary_prompt"] = summary_prompt
                
            summary_prompts = [meta["summary_prompt"] for meta in todo_meta]
            summary_resps = get_response_batch(summary_prompts, batch_size=batch_size)
            if len(summary_resps) != len(todo_users):
                raise RuntimeError(f"summary prompt not match")
            for user_idx, user in enumerate(todo_users):
                user_profile[user] = summary_resps[user_idx]
                pbar.update(1)
            with open(f"./user_profile_time.pkl", "wb") as f:
                pickle.dump(user_profile, f)
    except Exception as e:
        print("error:", e)
        with open(f"./user_profile_time.pkl", "wb") as f:
            pickle.dump(user_profile, f)
    if len(user_profile) == len(partitioned_user_inter):
        break
pbar.close()



user_emb = {}
while 1:
    try:
        todo_keys = [k for k, v in user_profile.items() if k not in user_emb.keys()]
        if len(todo_keys)==0:
            break
        
        batch_texts = [user_profile[k] for k in todo_keys]
        batch_embs = text2emb_batch(batch_texts, batch_size=8)
        for idx, uid in enumerate(todo_keys):
            user_emb[uid] = batch_embs[idx]
    except Exception as e:
        print(e)
        continue
    if len(user_emb) == len(user_profile):
        break
ordered_raw_uids = list(all_user_mapper.str2id.keys())
total_user_num = len(ordered_raw_uids)
sample_emb_dim = user_emb[ordered_raw_uids[1]].shape[0]
emb_list = np.zeros((total_user_num, sample_emb_dim), dtype=np.float32)

for raw_uid in tqdm(ordered_raw_uids, desc="fill emb by all_user_mapper order"):
    if raw_uid != "<PAD>":

        internal_id = all_user_mapper.str2id[raw_uid]
        arr_idx = internal_id   
        try:
            emb_list[arr_idx] = user_emb[raw_uid]
        except KeyError:
            pass

pickle.dump(emb_list, open(f"./usr_profile_emb_time.pkl", "wb"))
