import numpy as np
import torch
import pickle
from transformers import AutoTokenizer, AutoModel
from config import get_args
from collections import defaultdict, deque
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
import random
from tqdm import tqdm
from data_processor import GiftCardDataProcessor, worker_init_fn, IDMapper
from collections import defaultdict, deque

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
prompt_template = "The user has visited following fashions: \n<HISTORY> \nplease conclude the user's perference."
def get_user_prompt(history):

    user_str = copy.deepcopy(prompt_template)
    hist_str = ""
    for item in history:
        try:    # some item does not have title
            item_str = metatitle[item]
            hist_str = hist_str + item_str + ", "
        except:
            continue

    # limit the prompt length
    if len(hist_str) > 8000:
        hist_str = hist_str[-8000:]

    user_str = user_str.replace("<HISTORY>", hist_str)

    return user_str
user_data = {}
user_history=defaultdict(list)
#获取所有训练集用户交互构造用户embedding
for rev in tqdm(target_train_raw):
    u = rev["reviewerID"]
    i = rev["asin"]
    user_history[u].append(i)

for user,history  in tqdm(user_history.items()):
    user_data[user] = get_user_prompt(history)
def get_response(prompt):
   
    inputs = tokenizer(
        prompt,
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
user_emb = {}
for user,prompt in user_data.items():
    user_emb[user] = get_response(prompt)


ordered_raw_uids = list(user_mapper.str2id.keys())
total_user_num = len(ordered_raw_uids)

first_key, first_emb = next(iter(user_emb.items()))
sample_emb_dim = first_emb.shape[0]
emb_list = np.zeros((total_user_num, sample_emb_dim), dtype=np.float32)
for raw_uid in tqdm(ordered_raw_uids, desc="fill emb by all_user_mapper order"):
    if raw_uid != "<PAD>":

        internal_id = user_mapper.str2id[raw_uid]
        arr_idx = internal_id   
        try:
            emb_list[arr_idx] = user_emb[raw_uid]
        except KeyError:
            pass

emb_list = np.array(emb_list)
pickle.dump(emb_list, open("usr_emb_np_2.pkl", "wb"))