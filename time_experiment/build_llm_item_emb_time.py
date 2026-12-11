# .py
import numpy as np
import torch
import pickle
from transformers import AutoTokenizer, AutoModel
from config_time import get_args
from dataset_process import build_seq_samples, SeqDataset
from data_processor_time import GiftCardDataProcessor, worker_init_fn, IDMapper
from collections import defaultdict, deque
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import random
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

MODEL_PATH = args.save_llm_path
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModel.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.float16,
    device_map="auto"
)
model.eval()

def get_item_embedding(title, description):
    text = f"item title：{title} \n item description：{description}"
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=512
    ).to("cuda")
    with torch.no_grad():
        outputs = model(**inputs, output_hidden_states=True)
    hidden = outputs.hidden_states[-1]
    emb = hidden.mean(dim=1)
    emb = torch.nn.functional.normalize(emb, p=2, dim=-1)
    return emb.squeeze(0).cpu().numpy()

# 1.计算源域item的embedding
#原论文是直接属性名称：属性
source_record=dict()
source_neg_iids_dict=dict()
source_item_emb_cache = dict()  # item_id -> embedding

for uid, history_list in source_user_item_raw.items():
    for item_id, _, _ in history_list:
        if item_id not in source_item_emb_cache:
            title=source_title.get(item_id,'')
            desc=source_metadata.get(item_id,'')
            source_item_emb_cache[item_id] = get_item_embedding(title, desc)

source_emb_dim = source_item_emb_cache[next(iter(source_item_emb_cache.keys()))].shape[-1]

source_llm_item_emb = np.zeros((source_num_item + 1, source_emb_dim), dtype=np.float32)
for raw_item_id, emb in source_item_emb_cache.items():
    iid = source_item_mapper.encode(raw_item_id)
    source_llm_item_emb[iid] = emb
save_path = args.save_llm_origin_source_path
with open(save_path, "wb") as f:
    pickle.dump(source_llm_item_emb, f, protocol=pickle.HIGHEST_PROTOCOL)
#训练目标域LLM
record=dict()
neg_iids_dict=dict()
item_emb_cache = dict()  # item_id -> embedding

for uid, history_list in user_item_raw.items():
    for item_id, _, _ in history_list:
        if item_id not in item_emb_cache:
            title=metatitle.get(item_id,'')
            desc=metadata.get(item_id,'')
            item_emb_cache[item_id] = get_item_embedding(title, desc)

emb_dim = item_emb_cache[next(iter(item_emb_cache.keys()))].shape[-1]

llm_item_emb = np.zeros((num_item + 1, emb_dim), dtype=np.float32)
for raw_item_id, emb in item_emb_cache.items():
    iid = item_mapper.encode(raw_item_id)
    llm_item_emb[iid] = emb

save_path = args.save_llm_origin_path
with open(save_path, "wb") as f:
    pickle.dump(llm_item_emb, f, protocol=pickle.HIGHEST_PROTOCOL)
             