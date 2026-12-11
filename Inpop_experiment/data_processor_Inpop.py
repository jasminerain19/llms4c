import json
import numpy as np
import random
from collections import defaultdict, deque
from stable_baselines3.common.logger import configure
from typing import Dict, List, Tuple, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import TD3
from stable_baselines3.common.noise import OrnsteinUhlenbeckActionNoise
from stable_baselines3.common.monitor import Monitor
import gc
from torch_rechub.basic.layers import FM, MLP, LR, EmbeddingLayer
from torch_rechub.basic.features import SparseFeature
import os
from torch.nn.utils import spectral_norm
from torch.utils.data import DataLoader
import math
import re
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers import AutoModel
import pickle
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
os.environ["TORCH_USE_CUDA_DSA"] = "1"

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["TORCHDYNAMO_DISABLE"] = "1"
os.environ["TORCH_COMPILE_DISABLE"] = "1"
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch.use_deterministic_algorithms(True)
from config import get_args
args = get_args()
seed=args.split_seed

random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)

def worker_init_fn(worker_id):
    seed_base = args.seed
    worker_seed = seed_base + worker_id * 1000
    random.seed(worker_seed)
    np.random.seed(worker_seed)
    torch.manual_seed(worker_seed)
    torch.cuda.manual_seed(worker_seed)
class GiftCardDataProcessor:
    def __init__(self, 
                 source_reviews_path: str,
                 source_meta_path: str,
                 reviews_path: str,
                 meta_path: str,
                 threshold: int = 4,
                 tail_ratio: float=0.8): 
        self.reviews_path = reviews_path
        self.meta_path = meta_path
        self.source_reviews_path = source_reviews_path
        self.source_meta_path = source_meta_path
        self.threshold = threshold
        self.tail_ratio = tail_ratio
        
        self.reviews = [] 
        self.metadata = {}  
        self.metatitle={}
        self.source_metatitle={}
        self.source_reviews = [] 
        self.source_metadata = {}
     
        self.user_items = defaultdict(list)  # user_id -> [(item_id, rating), ...]
        self.item_users = defaultdict(list)  # item_id -> [(user_id, rating), ...]
        self.source_user_items =defaultdict(list)
        self.source_item_users = defaultdict(list)
        self.source_train_user_items = defaultdict(list)
        self.source_val_user_items = defaultdict(list)
        self.train_user_items=defaultdict(list)
        self.val_user_items = defaultdict(list)
        self.test_user_items = defaultdict(list)
        self.threshold_data=defaultdict(list)
        self.source_train_items_user=defaultdict(list)
        self.train_item_users=defaultdict(list)
        self.source_cnt2items = defaultdict(list)
        self.cnt2items = defaultdict(list)
        self.tail_items = set()
        self.head_items = set()

        self.bucket={}
        self.train_data = []
        self.val_data = []
        self.test_data = []
        self.timethreshold_data=[]
        self.source_train_data=[]
        self.source_val_data=[]
        self.source_data=[]
    def subsample_users_by_ratio(self, ratio=0.1):
        all_target_users = list(self.user_items.keys())
        target_sample_num = int(len(all_target_users) * ratio)
 
        sampled_target_users = random.sample(all_target_users, k=target_sample_num)
        sampled_target_set = set(sampled_target_users)
    
        self.reviews = [r for r in self.reviews if r["reviewerID"] in sampled_target_set]
        
        self.user_items.clear()
        self.item_users.clear()
        self.user_items = defaultdict(list)
        self.item_users = defaultdict(list)
        for r in self.reviews:
            u, i, score, t = r["reviewerID"], r["asin"], r["overall"], r["unixReviewTime"]
            self.user_items[u].append((i, score, t))
            self.item_users[i].append((u, score, t))
    
     
        all_source_users = list(self.source_user_items.keys())
        total_source = int(len(all_source_users) * 0.1)
        keep_aligned = len(sampled_target_set)
        need_extra = max(0, total_source - keep_aligned)
    
        source_candidates = sorted([uid for uid in all_source_users if uid not in sampled_target_set])

        extra_source_users = random.sample(source_candidates, k=need_extra) if need_extra>0 else []
    
        final_source_uid = sampled_target_set | set(extra_source_users)

        self.source_reviews = [r for r in self.source_reviews if r["reviewerID"] in final_source_uid]
  
        self.source_user_items.clear()
        self.source_item_users.clear()
        self.source_user_items = defaultdict(list)
        self.source_item_users = defaultdict(list)
        for r in self.source_reviews:
            u, i, score, t = r["reviewerID"], r["asin"], r["overall"], r["unixReviewTime"]
            self.source_user_items[u].append((i, score, t))
            self.source_item_users[i].append((u, score, t))
    def load_reviews(self,reviews_path,is_target) -> None:
        buffer = []
        brace_depth = 0 
        in_string = False
        escape_flag = False
        with open(reviews_path, 'r', encoding='utf-8') as f:
            for line in f:
                for char in line:
                    buffer.append(char)
                    if escape_flag:
                        escape_flag = False
                        continue
                    if char == '\\':
                        escape_flag = True
                        continue
                    if char == '"':
                        in_string = not in_string
                    if not in_string:
                        if char == '{':
                            brace_depth += 1
                        elif char == '}':
                            brace_depth -= 1
                            if brace_depth == 0:
                                full_json_str = ''.join(buffer)
                                try:
                                    review = json.loads(full_json_str)
                                except json.JSONDecodeError as e:
                                    buffer = []
                                    brace_depth = 0
                                    in_string = False
                                    escape_flag = False
                                    continue
                                asin = review['asin']
                                if is_target:
                                    desc = self.metadata.get(asin,'')
                                    if desc.strip() != '':
                                        self.reviews.append(review)
                                        user_id = review['reviewerID']
                                        item_id = review['asin']
                                        rating = review['overall']
                                        time = review['unixReviewTime']
                                        self.user_items[user_id].append((item_id, rating, time))
                                        self.item_users[item_id].append((user_id, rating, time))
                    
                                    buffer = []
                                    brace_depth = 0
                                    in_string = False
                                    escape_flag = False
                                else:
                                    desc = self.source_metadata.get(asin,'')
                                    if desc.strip() != '':
                                        self.source_reviews.append(review)
                                        user_id = review['reviewerID']
                                        item_id = review['asin']
                                        rating = review['overall']
                                        time = review['unixReviewTime']
                                        self.source_user_items[user_id].append((item_id, rating, time))
                                        self.source_item_users[item_id].append((user_id, rating, time))
                    
                                    buffer = []
                                    brace_depth = 0
                                    in_string = False
                                    escape_flag = False
                                

    def load_metadata(self,meta_path,is_target) -> None:
        buffer = []
        brace_depth = 0
        in_string = False
        escape_flag = False
        with open(meta_path, 'r', encoding='utf-8') as f:
            for line in f:
                for char in line:
                    buffer.append(char)
                    if escape_flag:
                        escape_flag = False
                        continue
                    if char == '\\':
                        escape_flag = True
                        continue
                    if char == '"':
                        in_string = not in_string
                    if not in_string:
                        if char == '{':
                            brace_depth += 1
                        elif char == '}':
                            brace_depth -= 1
                            if brace_depth == 0:
                                full_json_str = ''.join(buffer)
                                try:
                                    meta = json.loads(full_json_str)
                                except json.JSONDecodeError as e:
                                    print(f"解析meta出错：{e}")
                                    buffer = []
                                    brace_depth = 0
                                    in_string = False
                                    escape_flag = False
                                    continue
                                
                                asin = meta.get('asin', '')
                                description = meta.get('description', [])
                                title= meta.get('title', '')
                                if description and isinstance(description, list) and len(description) > 0:
                                    desc = description[0]
                                else:
                                    desc = meta.get('title', '')
                                if is_target:
                                    if len(desc) > 120:
                                        desc = desc[:120] 
                                        space_pos = desc.rfind(" ")
                                        desc = desc[:space_pos]
                                        desc = desc+'...'
                                    self.metadata[asin] = desc
                                    self.metatitle[asin]=title
                                else:
                                    if len(desc) > 120:
                                        desc = desc[:120] 
                                        space_pos = desc.rfind(" ")
                                        desc = desc[:space_pos]
                                        desc = desc+'...'
                                    self.source_metadata[asin] = desc
                                    self.source_metatitle[asin]=title
                                buffer = []
                                brace_depth = 0
                                in_string = False
                                escape_flag = False
    def filter_sparse_interactions(self, min_interact=5,is_target=True):
        if is_target:
            users = set(self.user_items.keys())
            items = set(self.item_users.keys())
            for iteration in range(10):
             
                user_counts = {}
                for u in users:
                    count = sum(1 for i, _, _ in self.user_items[u] if i in items)
                    user_counts[u] = count
                
                valid_users = {u for u, count in user_counts.items() if count >= min_interact}
               
                item_counts = {}
                for i in items:
                    count = sum(1 for u, _, _ in self.item_users[i] if u in valid_users)
                    item_counts[i] = count
                valid_items = {i for i, count in item_counts.items() if count >= min_interact}
                
                if valid_users == users and valid_items == items:
                    break
                users = valid_users
                items = valid_items

            self.reviews = [r for r in self.reviews if r["reviewerID"] in valid_users and r["asin"] in valid_items]
            
            self.user_items.clear()
            self.item_users.clear()
            for r in self.reviews:
                u, i, score, t = r["reviewerID"], r["asin"], r["overall"], r["unixReviewTime"]
                self.user_items[u].append((i, score, t))
                self.item_users[i].append((u, score, t))
        else:
            users = set(self.source_user_items.keys())
            items = set(self.source_item_users.keys())
            for iteration in range(10):
             
                user_counts = {}
                for u in users:
                    count = sum(1 for i, _, _ in self.source_user_items[u] if i in items)
                    user_counts[u] = count
                
                valid_users = {u for u, count in user_counts.items() if count >= min_interact}
               
                item_counts = {}
                for i in items:
                    count = sum(1 for u, _, _ in self.source_item_users[i] if u in valid_users)
                    item_counts[i] = count
                valid_items = {i for i, count in item_counts.items() if count >= min_interact}
                
                if valid_users == users and valid_items == items:
                    break
                users = valid_users
                items = valid_items

            self.source_reviews = [r for r in self.source_reviews if r["reviewerID"] in valid_users and r["asin"] in valid_items]
            
            self.source_user_items.clear()
            self.source_item_users.clear()
            for r in self.source_reviews:
                u, i, score, t = r["reviewerID"], r["asin"], r["overall"], r["unixReviewTime"]
                self.source_user_items[u].append((i, score, t))
                self.source_item_users[i].append((u, score, t))
    

    def identify_tail_items(self) -> None:
        # 统计每个物品的交互次数
        item_counts = {item_id: len(users) for item_id, users in self.item_users.items()}
        sorted_items = sorted(item_counts.items(), key=lambda x: x[1])
        tail_count = int(len(sorted_items) * self.tail_ratio)
        self.tail_items = {item_id for item_id, _ in sorted_items[:tail_count]}
        self.head_items = {item_id for item_id, _ in sorted_items[tail_count:]}
        
        print(f"Tail items: {len(self.tail_items)}")
        print(f"Head (popular) items: {len(self.head_items)}")
        if self.tail_items:
            min_tail = min(self.tail_items, key=lambda x: item_counts[x])
            max_tail = max(self.tail_items, key=lambda x: item_counts[x])
            print(f"Tail items min/max interactions: {item_counts[min_tail]}/{item_counts[max_tail]}")
        if self.head_items:
            min_head = min(self.head_items, key=lambda x: item_counts[x])
            max_head = max(self.head_items, key=lambda x: item_counts[x])
            print(f"Head items min/max interactions: {item_counts[min_head]}/{item_counts[max_head]}")
    
    def convert_ratings_to_binary(self,is_target) -> None:
        if is_target:
            positive = 0
            negative = 0
    
            for review in self.reviews:
                rating = review['overall']
                bin_r = 1 if rating >= self.threshold else 0
                review['binary_rating'] = bin_r
                if bin_r == 1:
                    positive += 1
                else:
                    negative += 1
            
            print(f"Positive samples: {positive} ({positive/len(self.reviews)*100:.2f}%)")
            print(f"Negative samples: {negative} ({negative/len(self.reviews)*100:.2f}%)")
    
            self.user_items.clear()
            self.item_users.clear()
            self.user_items = defaultdict(list)
            self.item_users = defaultdict(list)
            for review in self.reviews:
                user_id = review['reviewerID']
                item_id = review['asin']
                bin_r = review['binary_rating']
                time=review['unixReviewTime']
                self.user_items[user_id].append((item_id, bin_r,time))
                self.item_users[item_id].append((user_id, bin_r,time))
        else:
            positive = 0
            negative = 0
    
            for review in self.source_reviews:
                rating = review['overall']
                bin_r = 1 if rating >= self.threshold else 0
                review['binary_rating'] = bin_r
                if bin_r == 1:
                    positive += 1
                else:
                    negative += 1
            
            print(f"Positive samples: {positive} ({positive/len(self.source_reviews)*100:.2f}%)")
            print(f"Negative samples: {negative} ({negative/len(self.source_reviews)*100:.2f}%)")
    
            self.source_user_items.clear()
            self.source_item_users.clear()
            self.source_user_items = defaultdict(list)
            self.source_item_users = defaultdict(list)
            for review in self.source_reviews:
                user_id = review['reviewerID']
                item_id = review['asin']
                bin_r = review['binary_rating']
                time=review['unixReviewTime']
                self.source_user_items[user_id].append((item_id, bin_r,time))
                self.source_item_users[item_id].append((user_id, bin_r,time))
    def get_bucket_dist(self,item_cnt_dict):
        bucket = {"1-4":0, "5-9":0, "10-19":0, "20+":0}
        self.bucket={"1-4":[], "5-9":[], "10-19":[], "20+":[]}
        total_inter = 0
        item_num = len(item_cnt_dict)
        if item_num == 0:
            return bucket, 0.0
        for iid,cnt in item_cnt_dict.items():
            total_inter += cnt
            if 1 <= cnt <=4:
                bucket["1-4"] +=1
                self.bucket["1-4"].append(iid)
            elif 5 <= cnt <=9:
                bucket["5-9"] +=1
                self.bucket["5-9"].append(iid)
            elif 10 <= cnt <=19:
                bucket["10-19"] +=1
                self.bucket["10-19"].append(iid)
            else:
                bucket["20+"] +=1
                self.bucket["20+"].append(iid)
        avg = total_inter / item_num
        return bucket, round(avg, 2)
    def print_domain_item_bucket_stat(self):
        
        source_item_cnt = {iid: len(v) for iid, v in self.source_item_users.items()}
        s_bucket, s_avg = self.get_bucket_dist(source_item_cnt)
        target_item_cnt = {iid: len(v) for iid, v in self.item_users.items()}
        t_bucket, t_avg = self.get_bucket_dist(target_item_cnt)
       
    def filter_shared_users(self):
        target_u = {review["reviewerID"] for review in self.reviews}
        source_u = {review["reviewerID"] for review in self.source_reviews}
        share_u = set(target_u) & set(source_u)
        self.reviews = [review for review in self.reviews if review["reviewerID"] in share_u]
        # self.source_reviews = [source_review for source_review in self.source_reviews if source_review["reviewerID"] in share_u]
        self.user_items.clear()
        self.item_users.clear()
        self.source_user_items.clear()
        self.source_item_users.clear()
        for r in self.reviews:
            u, i, score, t = r["reviewerID"], r["asin"], r["overall"], r["unixReviewTime"]
            self.user_items[u].append((i, score, t))
            self.item_users[i].append((u, score, t))
        for r in self.source_reviews:
            u, i, score, t = r["reviewerID"], r["asin"], r["overall"], r["unixReviewTime"]
            self.source_user_items[u].append((i, score, t))
            self.source_item_users[i].append((u, score, t))
    def print_target_tail_detail(self):
   
        item_cnt = {iid: len(users) for iid, users in self.item_users.items()}
        total = len(item_cnt)
     
        
       
    def split_data(self, train_ratio: float = 0.7) -> None:
        head_reviews = []
        tail_reviews = []
        for review in self.reviews:
            item_id = review['asin']
            if item_id in self.head_items:
                head_reviews.append(review)
            elif item_id in self.tail_items:
                tail_reviews.append(review)
        
        print(f"Head reviews: {len(head_reviews)}")
        print(f"Tail reviews: {len(tail_reviews)}")

        random.shuffle(tail_reviews)
        tail_total = len(tail_reviews)
        train_tail_size = int(tail_total * train_ratio)
        val_tail_size = (tail_total - train_tail_size) // 2
        
        train_tail = tail_reviews[:train_tail_size]
        val_tail = tail_reviews[train_tail_size:train_tail_size + val_tail_size]
        test_tail = tail_reviews[train_tail_size + val_tail_size:]
        
        self.train_data = head_reviews + train_tail
        self.val_data = val_tail
        self.test_data = test_tail
        self.timethreshold_data=val_tail+test_tail
        for r in self.train_data:
            u = r["reviewerID"]
            i = r["asin"]
            bin_r = r["binary_rating"]
            t = r["unixReviewTime"]
            self.train_user_items[u].append((i, bin_r, t))
            self.train_item_users[i].append((u, bin_r, t))
            self.val_user_items[u].append((i, bin_r, t))
        for r in self.val_data:
            u = r["reviewerID"]
            i = r["asin"]
            bin_r = r["binary_rating"]
            t = r["unixReviewTime"]
            self.val_user_items[u].append((i, bin_r, t))
        for r in self.test_data:
            u = r["reviewerID"]
            i = r["asin"]
            bin_r = r["binary_rating"]
            t = r["unixReviewTime"]
            self.test_user_items[u].append((i, bin_r, t))
        for r in self.timethreshold_data:
            u = r["reviewerID"]
            i = r["asin"]
            bin_r = r["binary_rating"]
            t = r["unixReviewTime"]
            self.threshold_data[u].append((i, bin_r, t))
        
        print(f"Train: {len(self.train_data)} ({len(head_reviews)} head + {len(train_tail)} tail)")
        print(f"Val: {len(self.val_data)} (all tail)")
        print(f"Test: {len(self.test_data)} (all tail)")
    def build_train_item_bucket(self):
       
   
        for iid, user_list in self.train_item_users.items():
            cnt = len(user_list)
            self.cnt2items[cnt].append(iid)
        
    def build_source_train_item_bucket(self):
       
        
        for iid, user_list in self.source_train_items_user.items():
            cnt = len(user_list)
            self.source_cnt2items[cnt].append(iid)
    def split_source_domain_random_80_20(self):
       
        
        user_target_min_time = dict()
        for uid, item_list in self.threshold_data.items():
            t_list = [t for (iid, bin_r, t) in item_list]
            min_t = min(t_list)
            user_target_min_time[uid] = min_t

        source_valid_reviews = []
        for r in self.source_reviews:
            uid = r["reviewerID"]
            src_t = r["unixReviewTime"]
            # some user maybe not in val datasets
            if uid in user_target_min_time.keys():
                u_min_t = user_target_min_time[uid]
            else:
                u_min_t=1e20
            if src_t < u_min_t:
                source_valid_reviews.append(r)

        random.shuffle(source_valid_reviews)
        split_idx = int(len(source_valid_reviews)*0.8)
        source_train_reviews = source_valid_reviews[:split_idx]
        source_val_reviews = source_valid_reviews[split_idx:]
        self.source_data=source_valid_reviews
        self.source_train_data=source_train_reviews
        self.source_val_data=source_val_reviews
        for r in source_train_reviews:
            uid = r["reviewerID"]
            iid = r["asin"]
            bin_r = r["binary_rating"]
            t = r["unixReviewTime"]
            self.source_train_user_items[uid].append((iid, bin_r, t))
            self.source_train_items_user[iid].append((uid, bin_r, t))
        for r in source_val_reviews:
            uid = r["reviewerID"]
            iid = r["asin"]
            bin_r = r["binary_rating"]
            t = r["unixReviewTime"]
            self.source_val_user_items[uid].append((iid, bin_r, t))
        #

        self.source_user_items.clear()
        self.source_item_users.clear()
        for r in self.source_data:
            u, i, score, t = r["reviewerID"], r["asin"], r["binary_rating"], r["unixReviewTime"]
            self.source_user_items[u].append((i, score, t))
            self.source_item_users[i].append((u, score, t))
    def pre_sample_eval_neg_items(self,user_items,item_bucket, all_item, all_item_history,save_path, neg_num=99):
        iid2cnt = {}
        for cnt, iid_list in item_bucket.items():
            for iid in iid_list:
                iid2cnt[iid] = cnt
        print("==== item_bucket keys ====")
        print(sorted(item_bucket.keys()))
        print("==== bucket size ====")
        for k in sorted(item_bucket.keys()):
            print(f"cnt={k}, item count={len(item_bucket[k])}")
        eval_candidate = dict()
        for user, seq in tqdm(user_items.items()):
            pos_items = set([iid for iid, r, t in seq if r == 1])
            if len(pos_items) == 0:
                continue
            all_item_set=set(all_item)
            candidate = all_item_set - set([iid for iid, r, t in all_item_history[user]])
            
            
            for pos_item in pos_items:
                
                cnt=iid2cnt.get(pos_item,1)
                
                
                candidate_per = set(item_bucket[cnt])
                
                candidate_pool_pre = candidate & candidate_per
                delta = 1
                delta_max = 40
                while len(candidate_pool_pre) < neg_num and delta <= delta_max:
                    bucket_p1 = set(item_bucket.get(cnt + delta, []))
                    bucket_p2 = set(item_bucket.get(cnt - delta, []))
                    candidate_pool_pre |= bucket_p1 | bucket_p2
                    candidate_pool_pre &= candidate
                    delta += 1
               
                if len(candidate_pool_pre) < neg_num:
                    print(cnt)
                    print(len(candidate_pool_pre))
                candidate_pool=  sorted([iid for iid in all_item if iid in candidate_pool_pre])
                neg_samples = random.sample(candidate_pool, k=neg_num)
                eval_candidate[(user, pos_item)] =  neg_samples
        with open(save_path, "wb") as f:
            pickle.dump(eval_candidate, f)
   
     
    def process(self, train_ratio: float = 0.7) -> Tuple[List, List, List, List]:
        self.load_metadata(self.meta_path,True)
        self.load_metadata(self.source_meta_path,False)
        self.load_reviews(self.reviews_path,True)
        self.load_reviews(self.source_reviews_path,False)

        user_item_max_time = dict() 
        user_item_best_review = dict() 
        for r in self.reviews:
            uid = r["reviewerID"]
            iid = r["asin"]
            t = r["unixReviewTime"]
            key = (uid, iid)
            if key not in user_item_max_time or t > user_item_max_time[key]:
                user_item_max_time[key] = t
                user_item_best_review[key] = r
        self.reviews = list(user_item_best_review.values())
  

        src_user_item_max_time = dict()
        src_user_item_best_review = dict()
        for r in self.source_reviews:
            uid = r["reviewerID"]
            iid = r["asin"]
            t = r["unixReviewTime"]
            key = (uid, iid)
            if key not in src_user_item_max_time or t > src_user_item_max_time[key]:
                src_user_item_max_time[key] = t
                src_user_item_best_review[key] = r
        self.source_reviews = list(src_user_item_best_review.values())
   
        self.filter_shared_users()
        self.subsample_users_by_ratio(0.2)

        self.filter_sparse_interactions(5,True)
        self.filter_sparse_interactions(5,False)
        # self.filter_shared_users()

        self.convert_ratings_to_binary(True)  
        self.convert_ratings_to_binary(False)  
        self.identify_tail_items()
        
        
        self.print_domain_item_bucket_stat()
        self.print_target_tail_detail()
        self.split_data(train_ratio)
        
        self.split_source_domain_random_80_20()
        self.build_train_item_bucket()
        self.build_source_train_item_bucket()
        # self.filter_shared_users()
        source_all_items= list(self.source_item_users.keys())
        target_all_items= list(self.item_users.keys())
       

        self.pre_sample_eval_neg_items(
                user_items=self.val_user_items,
                item_bucket=self.cnt2items,
                all_item=target_all_items,
                 all_item_history=self.user_items,
                save_path=args.target_val_path,
                neg_num=99
            )
        self.pre_sample_eval_neg_items(
                user_items=self.test_user_items,
                  item_bucket=self.cnt2items,
                all_item=target_all_items,
                 all_item_history=self.user_items,
                save_path=args.target_test_path,
                neg_num=99
            )

            # self.pre_sample_eval_neg_items(
            #     user_items=self.source_val_user_items,
            #     all_item=source_all_items,
            #       all_item_history=self.source_user_items,
            #     save_path=args.source_val_path,
            #     neg_num=99
            # )
       
        return self.train_data, self.val_data, self.test_data,self.source_data,self.source_train_data,self.source_val_data

class IDMapper:
    def __init__(self):
       
        self.str2id = {"<PAD>":0}
        self.id2str = ["<PAD>"]
    def encode(self, s: str) -> int:
        if s not in self.str2id:
            self.str2id[s] = len(self.id2str)
            self.id2str.append(s)
        return self.str2id[s]
    def decode(self, idx: int) -> str:
        return self.id2str[idx]
    def size(self):
        return len(self.id2str)


