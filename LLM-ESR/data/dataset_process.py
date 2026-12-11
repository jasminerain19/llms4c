from torch.utils.data import Dataset, DataLoader
import os
import pickle
import random
from config import get_args
import numpy as np
import torch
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

seed_split=args.split_seed
set_seed(seed_split)
def build_seq_samples(raw_data, user_item_dict, max_seq_len,user_all_item_dict,item_mapper):
    samples = []
    for sample in raw_data:
        uid = sample["reviewerID"]
        target_iid = sample["asin"]
        target_ts = sample["unixReviewTime"]
        rating=sample['binary_rating']
        #历史交互不要负交互

        hist_list = [ (item_mapper.encode(iid), ts) for (iid, r, ts) in user_item_dict[uid] if ts < target_ts and r == 1]
        
        all_hist=[item_mapper.encode(iid) for (iid, r, ts) in user_all_item_dict[uid]]
        hist_list.sort(key=lambda x:x[1])
        hist_iid = [x[0] for x in hist_list]
        if len(hist_iid)<1 or rating==0:
            continue
        
        seq = hist_iid[-max_seq_len:]
        samples.append({"uid":uid,"seq":seq, "pos":item_mapper.encode(target_iid),"all_hist":all_hist})
    return samples
class SeqDataset(Dataset):
    def __init__(self, samples, all_item_set, max_len,neg_item,item_mapper,pkl_path):
        self.samples = samples
        self.all_item_set = all_item_set
        self.max_len = max_len
        self.neg_item=neg_item
        self.item_mapper=item_mapper
        self.pre_candidate=None
        self.pkl_path=pkl_path
        if self.pkl_path is not None and os.path.exists(self.pkl_path):
            with open(self.pkl_path, "rb") as f:
                self.pre_candidate = pickle.load(f)
    def __len__(self):
        return len(self.samples)
    def __getitem__(self, idx):
        s = self.samples[idx]
        seq = s["seq"]
        pos = s["pos"]
        all_hist=s["all_hist"]
        uid=s['uid']
      
        seq = seq[-self.max_len:]
        pad_len = self.max_len - len(seq)
        seq_pad = [0] * pad_len+seq
        valid_len = len(seq)
        if valid_len >= self.max_len:
            positions = list(range(1, self.max_len + 1))
        else:
            positions = list(range(1, valid_len + 1))
            mask_len = self.max_len - valid_len
            positions = [0] * mask_len + positions
        if self.pre_candidate is None:
            neg_cand = random.sample(sorted([self.item_mapper.encode(x) for x in self.all_item_set if self.item_mapper.encode(x) not in all_hist]), self.neg_item)
        else:
            neg_cand=[self.item_mapper.encode(nid) for nid in self.pre_candidate[(uid,self.item_mapper.decode(pos))]]
        return {"uid":uid,"seq":seq_pad, "pos":pos, "neg_candidates":neg_cand,"positions":positions}