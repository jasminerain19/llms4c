from dataset_process import build_seq_samples,SeqDataset
from data_processor import GiftCardDataProcessor, worker_init_fn, IDMapper
from config import get_args
from collections import defaultdict, deque
import os
import random
import numpy as np
import torch
from torch.utils.data import DataLoader
import os
import torch
import pickle
import hashlib
args = get_args()

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
def md5sum_file(filepath):
    h = hashlib.md5()
    with open(filepath, 'rb') as f:
        while b := f.read(65536):
            h.update(b)
    return h.hexdigest()
seed_split=args.split_seed
set_seed(seed_split)

SOURCE_REVIEWS_PATH = args.SOURCE_REVIEWS_PATH
SOURCE_META_PATH = args.SOURCE_META_PATH 
TARGET_REVIEWS_PATH = args.TARGET_REVIEWS_PATH 
TARGET_META_PATH = args.TARGET_META_PATH
# 1. 加载处理数据
processor = GiftCardDataProcessor(
    source_reviews_path=SOURCE_REVIEWS_PATH,
    source_meta_path=SOURCE_META_PATH,
    reviews_path=TARGET_REVIEWS_PATH,
    meta_path=TARGET_META_PATH,
    threshold=4,
    tail_ratio=0.8
)
train_raw, val_raw, test_raw, source_raw,source_train_raw,source_val_raw = processor.process(train_ratio=0.7)
all_reviews = processor.reviews
metadata = processor.metadata
source_metadata=processor.source_metadata
user_item_raw = processor.user_items
#======过滤
source_user_item_raw=processor.source_user_items
item_user_raw = processor.item_users
train_user_item_raw=processor.train_user_items
source_train_user_item_raw=processor.source_train_user_items

val_user_item_raw=processor.val_user_items
head_reviews = [r for r in all_reviews if r["asin"] in processor.head_items]
metatitle=processor.metatitle
source_title=processor.source_metatitle
source_item_user_raw=processor.source_item_users
#====================目标域分桶情况==============
item_bucket=processor.bucket

# 全局交互矩阵
rating_matrix = defaultdict(dict)
for rev in train_raw:
    u = rev["reviewerID"]
    i = rev["asin"]
    r = rev["binary_rating"]
    rating_matrix[u][i] =  r
   
# ID映射
user_mapper = IDMapper()
item_mapper = IDMapper()
source_item_mapper = IDMapper()
all_user_mapper=IDMapper()
all_users = list(user_item_raw.keys())
all_items = list(item_user_raw.keys())
source_all_items= list(source_item_user_raw.keys())
source_all_users=list(source_user_item_raw.keys())
num_user=len(all_users)
num_item=len(all_items)
source_num_user=len(source_all_users)
source_num_item=len(source_all_items)
for u in all_users:
    user_mapper.encode(u)
for i in all_items:
    item_mapper.encode(i)
for i in source_all_items:
    source_item_mapper.encode(i)

target_user_set = set(user_item_raw.keys())
source_user_set = set(source_user_item_raw.keys())

inter_users = target_user_set & source_user_set
only_target = target_user_set - source_user_set
only_source = source_user_set - target_user_set
all_cross_user_set = target_user_set.union(source_user_set)
all_cross_users = sorted(list(all_cross_user_set))

all_user_mapper = IDMapper()
for u in all_cross_users:
    all_user_mapper.encode(u)
print(f"seq前的source_item_map长度 {len(source_item_mapper.str2id )}")
source_train_seq_samples = build_seq_samples(source_train_raw, source_train_user_item_raw,args.max_seq_len,source_user_item_raw,source_item_mapper)
source_val_seq_samples = build_seq_samples(source_val_raw, source_train_user_item_raw,args.max_seq_len,source_user_item_raw,source_item_mapper)
print(f"seq中的source_item_map长度{len(source_item_mapper.str2id )}")
source_train_ds = SeqDataset(source_train_seq_samples, source_all_items, args.max_seq_len,1,source_item_mapper,None)
source_val_ds = SeqDataset(source_val_seq_samples, source_all_items, args.max_seq_len,99,source_item_mapper,args.source_val_path)
print(f"seq后的source_item_map长度{len(source_item_mapper.str2id )}")


#构造

print(f"seq前的item_map长度 {len(item_mapper.str2id )}")
train_seq_samples = build_seq_samples(train_raw, processor.train_user_items,args.max_seq_len,user_item_raw,item_mapper)
val_seq_samples = build_seq_samples(val_raw, processor.train_user_items,args.max_seq_len,user_item_raw,item_mapper)
test_seq_samples = build_seq_samples(test_raw, processor.val_user_items,args.max_seq_len,user_item_raw,item_mapper)

#
print(f"seq中的item_map长度{len(item_mapper.str2id )}")
train_ds = SeqDataset(train_seq_samples, all_items, args.max_seq_len,1,item_mapper,None)
val_ds = SeqDataset(val_seq_samples, all_items, args.max_seq_len,99,item_mapper,args.target_val_path)
test_ds = SeqDataset(test_seq_samples, all_items, args.max_seq_len,99,item_mapper,args.target_test_path)

print(f"seq后的item_map长度{len(item_mapper.str2id )}")

inter_users=sorted(list(inter_users))
meta_data = {
    "inter_users": inter_users,
    "num_user": num_user,
    "num_item": num_item,
    "source_num_user": source_num_user,
    "source_num_item": source_num_item,
    "item_mapper": item_mapper,
    "source_item_mapper": source_item_mapper,
    "item_bucket": item_bucket,
    "all_items": all_items,
    "source_all_items": source_all_items,
    "train_seq_samples": train_seq_samples,
    "val_seq_samples": val_seq_samples,
    "test_seq_samples": test_seq_samples,
    "source_train_seq_samples": source_train_seq_samples,
    "source_val_seq_samples": source_val_seq_samples,
    "source_user_item_raw":source_user_item_raw,
    "user_item_raw":user_item_raw,
    "source_title":source_title,
    "metatitle":metatitle,
     "source_metadata":source_metadata,
    "metadata":metadata,
    "target_train_raw": train_raw,
    "target_val_raw": val_raw,
    "target_test_raw": test_raw,
    "source_train_raw": source_train_raw,
    "source_val_raw": source_val_raw,
    "all_user_mapper":all_user_mapper
}
save_path=args.dataset_meta_path
# save_path="md5_test1.pkl"

with open(save_path, "wb") as f:
    pickle.dump(meta_data, f)
# meta_md5 = md5sum_file(args.dataset_meta_path)
# print(f"md5sum {args.dataset_meta_path}  -> {meta_md5}")
