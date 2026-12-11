# here put the import lib
import copy
import numpy as np
from torch.utils.data import Dataset
from utils_new import random_neq
from data_utils import truncate_padding
from config import get_args

import os
import pickle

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
class CDSRSeq2SeqDataset(Dataset):
    '''The train dataset for Sequential recommendation with seq-to-seq loss'''

    def __init__(self, args, item_mapper,source_item_mapper,target_train_raw, source_train_raw, item_num_dict, max_len, uid_shuffle,inter_users,neg_num=1):
        
        super().__init__()
        self.item_numA = item_num_dict["0"]
        self.item_numB = item_num_dict["1"]
        self.item_num = self.item_numA + self.item_numB
        self.max_len = max_len
        self.neg_num = neg_num
        self.aug_seq = args.aug_seq
        self.aug_seq_len = args.aug_seq_len
        self.var_name = ["seq", "pos", "neg", "positions",
                         "seqA", "posA", "negA", "positionsA",
                         "seqB", "posB", "negB", "positionsB",
                         "target_domain", "domain_mask"]
        
        user_all_inter = dict()
        self.item_mapper=item_mapper
        self.source_item_mapper=source_item_mapper
       
        self.uid_shuffle=uid_shuffle
        for sample in target_train_raw:
       
            uid = sample["reviewerID"]
            iid = sample["asin"]
            ts = sample["unixReviewTime"]
            rating = sample["binary_rating"]
            if rating <=0:
                continue
            if uid not in user_all_inter:
                user_all_inter[uid] = []
            user_all_inter[uid].append((iid, ts, 0)) 
       
       
            
        for sample in source_train_raw:
            
            uid = sample["reviewerID"]
            
            iid = sample["asin"]
            ts = sample["unixReviewTime"]
            rating = sample["binary_rating"]
            if rating <= 0:
                continue
            
            if uid in inter_users:
                #目标域uid
                old_uid=self.uid_shuffle[uid]
                #训练都不控制时间
                
                if old_uid not in user_all_inter.keys():
                    print("有这情况")
                user_all_inter[old_uid].append((iid, ts, 1)) 
                
            elif uid not in user_all_inter.keys():
                user_all_inter[uid] = []
                #zz
                user_all_inter[uid].append((iid, ts, 1)) 
            else:
                #zz
                user_all_inter[uid].append((iid, ts, 1)) 
                
        #=============补充逻辑，如果交互历史为0，去掉===========
        remove_keys = []
        for key, jiaohu in user_all_inter.items():
            if len(jiaohu) <= 1:
                remove_keys.append(key)
        for k in remove_keys:
            del user_all_inter[k]
        self.data = []         
        self.domain_data = []  
        self.uid_list = []

       
  

        for uid, inter_list in user_all_inter.items():
            inter_list.sort(key=lambda x: x[1])
            iid_seq = [x[0] for x in inter_list]
            dom_seq = [x[2] for x in inter_list]
    
            self.data.append(iid_seq)
            self.domain_data.append(dom_seq)
            self.uid_list.append(uid)
    
        
    def __len__(self):

        return len(self.data)

    def __getitem__(self, index):
        
     
        inter = self.data[index]
        inter = np.array(inter)
        domain_mask = np.array(self.domain_data[index])
        
        all_inter = copy.deepcopy(inter)
        idx_src = np.where(domain_mask == 1)
        idx_tgt = np.where(domain_mask == 0)
        
        all_inter_int = np.zeros_like(all_inter, dtype=np.int64)
        all_inter_int[idx_tgt] = np.array([self.item_mapper.encode(s) for s in all_inter[idx_tgt]], dtype=np.int64)
        src_raw_ids = all_inter[idx_src]
        src_internal_ids = np.array([self.source_item_mapper.encode(s) for s in src_raw_ids], dtype=np.int64)
        all_inter_int[idx_src] = src_internal_ids + self.item_numA
        
        all_inter = all_inter_int
        target_domain = domain_mask[-1]
        seq, pos, neg, positions, mask = truncate_padding(all_inter, domain_mask, self.max_len, self.item_numA, self.item_numB,True)
        slice_len = self.max_len + 1
        inter_int_slice = all_inter[-slice_len:]
        dm_slice = np.array(domain_mask[-slice_len:])
        interA = inter_int_slice[dm_slice == 0]
        interB = inter_int_slice[dm_slice == 1]
        interB=interB-self.item_numA
        #更改回去局部
        # mask_valid = interB > 0
        # interB[mask_valid] = interB[mask_valid] -self.item_numA
        # interB[~mask_valid] = 0

        domain_maskA = dm_slice[dm_slice == 0]
        domain_maskB = dm_slice[dm_slice == 1]
        # 域A 在完整序列中的数量
#         len_before = (domain_mask == 0).sum()
# # 域A 在截断窗口中的数量
#         len_after = (dm_slice == 0).sum()
#         if len_before!=0:
#             ratio = len_after / len_before
#             if ratio!=1.0:
#                 print(ratio)
        seqA, posA, negA, positionsA, _ = truncate_padding(interA, domain_maskA, self.max_len, self.item_numA, self.item_numB,False)
        seqB, posB, negB, positionsB, _ = truncate_padding(interB, domain_maskB, self.max_len, self.item_numA, self.item_numB,False)
        
       
        if domain_mask[-self.max_len-1:][0] == 0 and (mask==1).sum() != 0: 
            index = np.where(mask==1)[0][0] # take out the first
            mask[index] = -1
        elif domain_mask[-self.max_len-1:][0] == 1 and (mask==0).sum() != 0: 
            index = np.where(mask==0)[0][0] # take out the first
            mask[index] = -1
        return {
    "seq": seq.tolist(),
    "pos": pos.tolist(),
    "neg": neg.tolist(),
    "positions": positions.tolist(),
    "seqA": seqA.tolist(),
    "posA": posA.tolist(),  
    "negA": negA.tolist(),
    "positionsA": positionsA.tolist(),
    "seqB": seqB.tolist(),
    "posB": posB.tolist(), 
    "negB": negB.tolist(),
    "positionsB": positionsB.tolist(),
    "target_domain": int(target_domain), 
    "mask": mask.tolist()
}


#这个构造逻辑有问题，没有加训练集的数据
class CDSREvalSeq2SeqDataset(Dataset):
    '''The train dataset for Sequential recommendation with seq-to-seq loss'''

    def __init__(self, args,item_mapper,source_item_mapper, target_val_raw,val_raw, target_train_raw, source_train_raw,item_num_dict, max_len,pkl_path,source_pkl_path,inter_users,uid_shuffle,neg_num=1):
        
        super().__init__()
        self.item_numA = item_num_dict["0"]
        self.item_numB = item_num_dict["1"]
        self.item_num = self.item_numA + self.item_numB
        self.item_mapper=item_mapper
        self.source_item_mapper=source_item_mapper
        self.max_len = max_len
        self.neg_num = neg_num
        self.aug_seq = args.aug_seq
        self.aug_seq_len = args.aug_seq_len
        self.var_name = ["seq", "pos", "neg", "positions",
                         "seqA", "posA", "negA", "positionsA",
                         "seqB", "posB", "negB", "positionsB",
                         "target_domain", "domain_mask"]
        self.pkl_path=pkl_path
        self.source_pkl_path=source_pkl_path

        if self.pkl_path is not None and os.path.exists(self.pkl_path):
            with open(self.pkl_path, "rb") as f:
                self.pre_candidate = pickle.load(f)
        if self.source_pkl_path is not None and os.path.exists(self.source_pkl_path):
            with open(self.source_pkl_path, "rb") as f:
                self.source_pre_candidate = pickle.load(f)
        self.uid_shuffle=uid_shuffle
        user_all_inter = dict()
        user_new_time=dict()
        #target domain0
        #z这个是基准z
        for sample in target_val_raw:
            uid = sample["reviewerID"]
            iid = sample["asin"]
            ts = sample["unixReviewTime"]
            rating = sample["binary_rating"]
            if rating <=0:
                continue
            if (uid,iid) not in user_all_inter:
                user_all_inter[(uid,iid)] = [(iid, ts, 0)]
                user_new_time[(uid,iid)]=ts
      
            
        #验证集要补充训练集的数据,训练集数据要早一点
        #target domain0
        for sample in target_train_raw:
            
            uid = sample["reviewerID"]
            hist_iid = sample["asin"]
            hist_ts = sample["unixReviewTime"]
            rating = sample["binary_rating"]
            if rating <=0:
                continue
            for key in list(user_all_inter.keys()):
                k_uid, _ = key
                if k_uid != uid:
                    continue
                target_ts = user_new_time[key]
                if hist_ts < target_ts:
                    user_all_inter[key].append((hist_iid, hist_ts, 0))
        for sample in val_raw:
            
            uid = sample["reviewerID"]
            
            hist_iid = sample["asin"]
            hist_ts = sample["unixReviewTime"]
            rating = sample["binary_rating"]
            if rating <= 0:
                continue
            for key in list(user_all_inter.keys()):
                k_uid, _ = key
                if k_uid != uid:
                    continue
                target_ts = user_new_time[key]
                if hist_ts < target_ts:
                    user_all_inter[key].append((hist_iid, hist_ts, 0))
        #过滤历史为空，和之前逻辑一致，
        remove_keys = []
        for key, jiaohu in user_all_inter.items():
            if len(jiaohu) <= 1:
                remove_keys.append(key)
        
        for k in remove_keys:
            del user_all_inter[k]
            del user_new_time[k]
   
                
        #之前的逻辑按照最后一条是源域还是目标域预测，现在我们限制一下只预测目标域
        #source domain1
        for sample in source_train_raw:
            
            uid = sample["reviewerID"]
            
            hist_iid = sample["asin"]
            hist_ts = sample["unixReviewTime"]
            rating = sample["binary_rating"]
            if rating <= 0:
                continue
            if uid not in inter_users:
                continue
            old_uid=self.uid_shuffle[uid]
            for key in list(user_all_inter.keys()):
                k_uid, _ = key
                if k_uid != old_uid:
                    continue
                
                target_ts = user_new_time[key]
                if hist_ts < target_ts:
                    user_all_inter[key].append((hist_iid, hist_ts, 1))
     #target domain0
        
        self.data = []         
        self.domain_data = []  
        self.uid_list = []
        for key, inter_list in user_all_inter.items():
            uid,_=key
            inter_list.sort(key=lambda x: x[1])
            iid_seq = [x[0] for x in inter_list]
            dom_seq = [x[2] for x in inter_list]
            self.data.append(iid_seq)
            self.domain_data.append(dom_seq)
            self.uid_list.append(uid)


    def __len__(self):

        return len(self.data)

    def __getitem__(self, index):
        uid=self.uid_list[index]
        inter = self.data[index]
        domain_mask = self.domain_data[index]
        domain_mask = np.array(domain_mask)
        target_domain = domain_mask[-1]
        inter = np.array(inter)
        all_inter = copy.deepcopy(inter)
        idx_src = np.where(domain_mask == 1)
        idx_tgt = np.where(domain_mask == 0)
        
        all_inter_int = np.zeros_like(all_inter, dtype=np.int64)
        all_inter_int[idx_tgt] = np.array([self.item_mapper.encode(s) for s in all_inter[idx_tgt]], dtype=np.int64)
        src_raw_ids = all_inter[idx_src]
        src_internal_ids = np.array([self.source_item_mapper.encode(s) for s in src_raw_ids], dtype=np.int64)
        all_inter_int[idx_src] = src_internal_ids + self.item_numA
        
        all_inter = all_inter_int
        pos = all_inter[-1]
        neg, negA, negB = [], [], []
        non_neg = list(all_inter)
        slice_len = self.max_len + 1
        inter_int_slice = all_inter[-slice_len:]
        dm_slice = np.array(domain_mask[-slice_len:])
        non_neg_A = list(inter_int_slice[dm_slice == 0])
        non_neg_B = list(inter_int_slice[dm_slice == 1]-self.item_numA)


        if target_domain == 0:
            per_neg=[self.item_mapper.encode(nid) for nid in self.pre_candidate[(uid,self.item_mapper.decode(pos))]]
        elif target_domain == 1:
            src_pos_internal = pos - self.item_numA
            per_neg=[self.source_item_mapper.encode(nid) for nid in self.source_pre_candidate[(uid,self.source_item_mapper.decode(src_pos_internal))]]
        else:
            raise ValueError
        neg.extend(per_neg)
        non_neg.extend(per_neg)
        for _ in range(self.neg_num):
            per_neg_A = random_neq(1, self.item_numA, non_neg_A)
            negA.append(per_neg_A)
            non_neg_A.append(per_neg_A)
            per_neg_B = random_neq(1, self.item_numB, non_neg_B)
            negB.append(per_neg_B)
            non_neg_B.append(per_neg_B)
        neg, negA, negB = np.array(neg), np.array(negA), np.array(negB)
        seq, _, _, positions, mask = truncate_padding(all_inter, domain_mask, self.max_len, self.item_numA, self.item_numB,True)

        interA = inter_int_slice[dm_slice == 0]
        interB = inter_int_slice[dm_slice == 1]
        ##==========单独训练防止越界============
        interB = interB -self.item_numA

        domain_maskA = dm_slice[dm_slice == 0]
        domain_maskB = dm_slice[dm_slice == 1]
        seqA, _, _, positionsA, _ = truncate_padding(interA, domain_maskA, self.max_len, self.item_numA, self.item_numB,False)
        seqB, _, _, positionsB, _ = truncate_padding(interB, domain_maskB, self.max_len, self.item_numA, self.item_numB,False)
        
        if len(np.where(domain_mask==0)[0]) == 0:
            
            posA = np.array(0)
        else:
            posA = all_inter[np.where(domain_mask==0)[0]][-1]
        if len(np.where(domain_mask==1)[0]) == 0:
            posB = np.array(0)
        else:
            # posB = all_inter[np.where(domain_mask==1)[0]][-1]
            posB = all_inter[np.where(domain_mask==1)[0]][-1]-self.item_numA
        if dm_slice[0] == 0 and (mask==1).sum() != 0: 
            index = np.where(mask==1)[0][0]
            mask[index] = -1
        elif dm_slice[0] == 1 and (mask==0).sum() != 0: 
            index = np.where(mask==0)[0][0]
            mask[index] = -1
        
        return {
    "seq": seq.tolist(),
    "pos": pos.tolist(),
    "neg": neg.tolist(),
    "positions": positions.tolist(),
    "seqA": seqA.tolist(),
    "posA": int(posA),  
    "negA": negA.tolist(),
    "positionsA": positionsA.tolist(),
    "seqB": seqB.tolist(),
    "posB": posB.tolist(), 
    "negB": negB.tolist(),
    "positionsB": positionsB.tolist(),
    "target_domain": int(target_domain), 
    "mask": mask.tolist(),
    "uid":uid
}

    


class CDSRRegSeq2SeqDatasetUser(CDSRSeq2SeqDataset):

    def __init__(self, args,item_mapper,source_item_mapper, target_train_raw, source_train_raw, item_num_dict, max_len,inter_users,uid_shuffle, neg_num=1):
        
        super().__init__(args, item_mapper,source_item_mapper,target_train_raw, source_train_raw, item_num_dict, max_len,inter_users, uid_shuffle,neg_num)
        self.item_mapper=item_mapper
        self.source_item_mapper=source_item_mapper
        self.var_name = ["seq", "pos", "neg", "positions",
                         "seqA", "posA", "negA", "positionsA",
                         "seqB", "posB", "negB", "positionsB",
                         "target_domain", "domain_mask",
                         "reg_A", "reg_B", "user_id"]

    def __getitem__(self, index):

        res = super().__getitem__(index)

        seq = res["seq"]
        pos = res["pos"]
        neg = res["neg"]
        positions = res["positions"]
        seqA = res["seqA"]
        posA = res["posA"]
        negA = res["negA"]
        positionsA = res["positionsA"]
        seqB = res["seqB"]
        posB = res["posB"]
        negB = res["negB"]
        positionsB = res["positionsB"]
        target_domain = res["target_domain"]
        mask = res["mask"]
        uid=self.uid_list[index]
        inter_raw = self.data[index][:-1]
        domain_mask = copy.deepcopy(self.domain_data[index][:-1])
        inter_raw = np.array(inter_raw)
        domain_mask = np.array(domain_mask)
    
        idx_src = np.where(domain_mask == 1)
        idx_tgt = np.where(domain_mask == 0)
        inter_int = np.zeros_like(inter_raw, dtype=np.int64)
        inter_int[idx_tgt] = np.array([self.item_mapper.encode(s) for s in inter_raw[idx_tgt]], dtype=np.int64)
        src_raw_ids = inter_raw[idx_src]
        src_internal_ids = np.array([self.source_item_mapper.encode(s) for s in src_raw_ids], dtype=np.int64)
        inter_int[idx_src] = src_internal_ids + self.item_numA
        inter = inter_int
       
        index_A = np.where(domain_mask==0)[0]
        index_B = np.where(domain_mask==1)[0]
        
        if len(index_A) == 0 or len(index_B) == 0:
            reg_A, reg_B = np.array([0]), np.array([0])
        else:
            reg_index_A = np.random.choice(index_A, 1)
            reg_index_B = np.random.choice(index_B, 1)
            reg_A = inter[reg_index_A]
            reg_B = inter[reg_index_B]
       
        return {
        "seq": seq,
        "pos": pos,
        "neg": neg,
        "positions": positions,
        "seqA": seqA,
        "posA": posA,
        "negA": negA,
        "positionsA": positionsA,
        "seqB": seqB,
        "posB": posB,
        "negB": negB,
        "positionsB": positionsB,
        "target_domain": target_domain,
        "mask": mask,
        "reg_A": reg_A,
        "reg_B": reg_B,
        "uid": uid
    }
