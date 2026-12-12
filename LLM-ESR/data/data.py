import os
import copy
import random
import numpy as np
from torch.utils.data import Dataset
from new_utils import random_neq
import pickle
import torch
class SeqDataset(Dataset):
    '''The train dataset for Sequential recommendation'''

    def __init__(self, data, item_num, max_len, neg_num=1):
        
        super().__init__()
        self.data = data
        self.item_num = item_num
        self.max_len = max_len
        self.neg_num = neg_num
        self.var_name = ["seq", "pos", "neg", "positions"]


    def __len__(self):

        return len(self.data)

    def __getitem__(self, index):

        inter = self.data[index]
        non_neg = copy.deepcopy(inter)
        pos = inter[-1]
        neg = []
        for _ in range(self.neg_num):
            per_neg = random_neq(1, self.item_num+1, non_neg)
            neg.append(per_neg)
            non_neg.append(per_neg)
        neg = np.array(neg)
        #neg = random_neq(1, self.item_num+1, inter)
        
        seq = np.zeros([self.max_len], dtype=np.int32)
        idx = self.max_len - 1
        for i in reversed(inter[:-1]):
            seq[idx] = i
            idx -= 1
            if idx == -1:
                break
        
        if len(inter) > self.max_len:
            mask_len = 0
            positions = list(range(1, self.max_len+1))
        else:
            mask_len = self.max_len - (len(inter) - 1)
            positions = list(range(1, len(inter)-1+1))
        
        positions= positions[-self.max_len:]
        positions = [0] * mask_len + positions
        positions = np.array(positions)

        return seq, pos, neg, positions
    
class Seq2SeqDataset(Dataset):
    '''The train dataset for Sequential recommendation with seq-to-seq loss'''

    def __init__(self, args, data, item_num, max_len, neg_num=1):
        
        super().__init__()
        self.data = data
        self.item_num = item_num
        self.max_len = max_len
        self.neg_num = neg_num
        self.aug_seq = args.aug_seq
        self.aug_seq_len = args.aug_seq_len
        self.var_name = ["seq", "pos", "neg", "positions"]


    def __len__(self):

        return len(self.data)

    def __getitem__(self, index):

        inter = self.data[index]
        non_neg = copy.deepcopy(inter)
        
        seq = np.zeros([self.max_len], dtype=np.int32)
        pos = np.zeros([self.max_len], dtype=np.int32)
        neg = np.zeros([self.max_len], dtype=np.int32)
        nxt = inter[-1]
        idx = self.max_len - 1
        for i in reversed(inter[:-1]):
            seq[idx] = i
            pos[idx] = nxt
            neg[idx] = random_neq(1, self.item_num+1, non_neg)
            nxt = i
            idx -= 1
            if idx == -1:
                break

        if self.aug_seq:
            seq_len = len(inter)
            pos[:- (seq_len - self.aug_seq_len) + 1] = 0
            neg[:- (seq_len - self.aug_seq_len) + 1] = 0
        
        if len(inter) > self.max_len:
            mask_len = 0
            positions = list(range(1, self.max_len+1))
        else:
            mask_len = self.max_len - (len(inter) - 1)
            positions = list(range(1, len(inter)-1+1))
        
        positions= positions[-self.max_len:]
        positions = [0] * mask_len + positions
        positions = np.array(positions)

        return seq, pos, neg, positions

class SeqDatasetAllUser(Seq2SeqDataset):
    '''The train dataset for Sequential recommendation'''

    def __init__(self, args, item_num, max_len,user_mapper,target_train_raw,target_val_raw,target_test_raw, neg_path,neg_num,item_mapper):
        
        super().__init__(args, [], item_num, max_len, neg_num)
        self.sim_user_num = args.sim_user_num
        self.sim_users = pickle.load(open("sim_user_100.pkl", "rb"))
        self.var_name = ["seq", "pos", "neg", "positions", "user_id", "sim_seq", "sim_positions"]
        self.item_mapper=item_mapper
        self.neg_path=neg_path
        self.pre_candidate=neg_path
        if target_test_raw is None and target_val_raw is None:
            user_all_inter = dict()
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
        elif target_test_raw is None:
            user_all_inter = dict()
            user_new_time=dict()
        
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
        else:
            user_all_inter = dict()
            user_new_time=dict()
            for sample in target_test_raw:
                uid = sample["reviewerID"]
                iid = sample["asin"]
                ts = sample["unixReviewTime"]
                rating = sample["binary_rating"]
                if rating <=0:
                    continue
                if (uid,iid) not in user_all_inter:
                    user_all_inter[(uid,iid)] = [(iid, ts, 0)]
                    user_new_time[(uid,iid)]=ts
          
                
           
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
            for sample in target_val_raw:
                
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
          
        self.user_mapper=user_mapper
        self.item_mapper=item_mapper
        self.neg_path=neg_path
        
        
        remove_keys = []
        for key, jiaohu in user_all_inter.items():
            if len(jiaohu) <= 1:
                remove_keys.append(key)

        for k in remove_keys:
            del user_all_inter[k]
        self.data = []         

        self.uid_list = []
        
       
  

        for key, inter_list in user_all_inter.items():
            inter_list.sort(key=lambda x: x[1])
            iid_seq = [x[0] for x in inter_list]
            if isinstance(key, tuple):
                uid, _ = key
            else:
                uid = key
            self.data.append(iid_seq)

            self.uid_list.append(uid)
        self.innerid2dataidx = dict()
        for data_idx, raw_uid in enumerate(self.uid_list):
            inner_uid = self.user_mapper.str2id[raw_uid]
        
            self.innerid2dataidx[inner_uid] = data_idx
     
        if self.neg_path is not None and os.path.exists(self.neg_path):
            with open(self.neg_path, "rb") as f:
                self.pre_candidate = pickle.load(f)
    def __len__(self):

        return len(self.data)

    def __getitem__(self, index):

        inter = self.data[index]
        inter= np.array([self.item_mapper.encode(s) for s in inter], dtype=np.int64)
        uid=self.uid_list[index]
        non_neg = copy.deepcopy(inter)


        seq = np.zeros([self.max_len], dtype=np.int32)
        pos = np.zeros([self.max_len], dtype=np.int32)
        neg = np.zeros([self.max_len], dtype=np.int32)
        nxt = inter[-1]
        idx = self.max_len - 1
        pos_num=inter[-1]
      
        for i in reversed(inter[:-1]):
            seq[idx] = i
            pos[idx] = nxt
            neg[idx] = random_neq(1, self.item_num+1, non_neg)
            nxt = i
            idx -= 1
            if idx == -1:
                break

        idx = self.max_len - 1
        if self.neg_path is not None:
            
          
            neg=[self.item_mapper.encode(nid) for nid in self.pre_candidate[(uid,self.item_mapper.decode(pos_num))]]
            neg=np.array(neg)
       
        if len(inter) > self.max_len:
            mask_len = 0
            positions = list(range(1, self.max_len+1))
        else:
            mask_len = self.max_len - (len(inter) - 1)
            positions = list(range(1, len(inter)-1+1))
        positions = positions[-self.max_len:]
        positions = [0] * mask_len + positions
        positions = np.array(positions)
   

        ### get the sequence of similar user
        u_id=self.user_mapper.str2id[uid]
        sim_users = self.sim_users[u_id][:self.sim_user_num]
        sim_seq, sim_positions = [], []
        for sim_user in sim_users:
            meta_seq, meta_positions = self._get_user_seq(sim_user)
            sim_seq.append(meta_seq)
            sim_positions.append(meta_positions)
        
        sim_seq = np.array(sim_seq)
        sim_positions = np.array(sim_positions)

        sim_seq = torch.from_numpy(sim_seq)
        sim_positions = torch.from_numpy(sim_positions)
         
        return {
    "seq": seq.tolist(),
    "pos": pos.tolist(),
    "neg": neg.tolist(),
    "positions": positions.tolist(),
    "index":index,
    "sim_seq": sim_seq,
    "sim_positions": sim_positions,
    "uid":uid
}

    def _get_user_seq(self, user):
        count=0
        if user not in self.innerid2dataidx.keys():
            pad_seq =  np.zeros([self.max_len], dtype=np.int32)
            pad_pos = np.zeros([self.max_len], dtype=np.int32)
            count+=1
            
            # print(user)
            return pad_seq, pad_pos
        
        uid=self.innerid2dataidx[user]
        ### get the sequence of required user
        inter = self.data[uid]
        inter= np.array([self.item_mapper.encode(s) for s in inter], dtype=np.int64)
        ### get the sequence of required user
       
        seq = np.zeros([self.max_len], dtype=np.int32)
        idx = self.max_len - 1
        for i in reversed(inter[:-1]):
            seq[idx] = i
            idx -= 1
            if idx == -1:
                break
        
        if len(inter) > self.max_len:
            mask_len = 0
            positions = list(range(1, self.max_len+1))
        else:
            mask_len = self.max_len - (len(inter) - 1)
            positions = list(range(1, len(inter)-1+1))
        
        positions = positions[-self.max_len:]
        positions = [0] * mask_len + positions
        positions = np.array(positions)

        return seq, positions
    




class Seq2SeqDatasetAllUser(Seq2SeqDataset):

    def __init__(self, args, data, item_num, max_len, neg_num=1):

        super().__init__(args, data, item_num, max_len, neg_num)
        self.sim_user_num = args.sim_user_num
        self.sim_users = pickle.load(open(os.path.join("./data/"+args.dataset+"/handled/", "sim_user_100.pkl"), "rb"))
        self.var_name = ["seq", "pos", "neg", "positions", "user_id", "sim_seq", "sim_positions"]


    def __getitem__(self, index):

        inter = self.data[index]
        non_neg = copy.deepcopy(inter)
        
        seq = np.zeros([self.max_len], dtype=np.int32)
        pos = np.zeros([self.max_len], dtype=np.int32)
        neg = np.zeros([self.max_len], dtype=np.int32)
        nxt = inter[-1]
        idx = self.max_len - 1
        for i in reversed(inter[:-1]):
            seq[idx] = i
            pos[idx] = nxt
            neg[idx] = random_neq(1, self.item_num+1, non_neg)
            nxt = i
            idx -= 1
            if idx == -1:
                break

        if self.aug_seq:
            seq_len = len(inter)
            pos[:- (seq_len - self.aug_seq_len) + 1] = 0
            neg[:- (seq_len - self.aug_seq_len) + 1] = 0
        
        if len(inter) > self.max_len:
            mask_len = 0
            positions = list(range(1, self.max_len+1))
        else:
            mask_len = self.max_len - (len(inter) - 1)
            positions = list(range(1, len(inter)-1+1))
        
        positions = positions[-self.max_len:]
        positions = [0] * mask_len + positions
        positions = np.array(positions)

        ### get the sequence of similar user
        sim_users = self.sim_users[index][:self.sim_user_num]
        sim_seq, sim_positions = [], []
        for sim_user in sim_users:
            meta_seq, meta_positions = self._get_user_seq(sim_user)
            sim_seq.append(meta_seq)
            sim_positions.append(meta_positions)
        
        sim_seq = np.array(sim_seq)
        sim_positions = np.array(sim_positions)

        return seq, pos, neg, positions, index, sim_seq, sim_positions
    

    def _get_user_seq(self, user):

        ### get the sequence of required user
        inter = self.data[user]
        seq = np.zeros([self.max_len], dtype=np.int32)
        idx = self.max_len - 1
        for i in reversed(inter[:-1]):
            seq[idx] = i
            idx -= 1
            if idx == -1:
                break

        if len(inter) > self.max_len:
            mask_len = 0
            positions = list(range(1, self.max_len+1))
        else:
            mask_len = self.max_len - (len(inter) - 1)
            positions = list(range(1, len(inter)-1+1))
        
        positions = positions[-self.max_len:]
        positions = [0] * mask_len + positions
        positions = np.array(positions)

        return seq, positions
    


class BertRecTrainDatasetAllUser(Dataset):
    '''The train dataset for Bert4Rec'''

    def __init__(self, args, data, item_num, max_len, neg_num=1):
        
        super().__init__()
        self.data = data
        self.item_num = item_num
        self.max_len = max_len
        self.neg_num = neg_num
        self.mask_prob = args.mask_prob
        self.sim_user_num = args.sim_user_num
        self.mask_token = item_num + 1
        self.sim_users = pickle.load(open(os.path.join("./data/"+args.dataset+"/handled/", "sim_user_100.pkl"), "rb"))
        self.var_name = ["seq", "pos", "neg", "positions", "user_id", "sim_seq", "sim_positions"]


    def __len__(self):

        return 2 * len(self.data)

    def __getitem__(self, index):

        tokens = []
        labels, neg_labels = [], []

        if index >= len(self.data):
            seq = self.data[index - len(self.data)]
            for s in seq:
                tokens.append(s)
                labels.append(0)
                neg_labels.append(0)
            labels[-1] = tokens[-1]
            neg_labels[-1] = random_neq(1, self.item_num+1, seq)
            tokens[-1] = self.mask_token

        else:
            seq = self.data[index]
   
            for s in seq:
                prob = random.random()
                if prob < self.mask_prob:
                    prob /= self.mask_prob

                    if prob < 0.8:
                        tokens.append(self.mask_token)
                    elif prob < 0.9:
                        tokens.append(random.randint(1, self.item_num))
                    else:
                        tokens.append(s)

                    labels.append(s)
                    neg = random_neq(1, self.item_num+1, seq)
                    neg_labels.append(neg)

                else:
                    tokens.append(s)
                    labels.append(0)
                    neg_labels.append(0)

        tokens = tokens[-self.max_len:]
        labels = labels[-self.max_len:]
        neg_labels = neg_labels[-self.max_len:]
        pos = list(range(1, len(tokens)+1))
        pos= pos[-self.max_len:]

        mask_len = self.max_len - len(tokens)
        
        tokens = [0] * mask_len + tokens
        labels = [0] * mask_len + labels
        neg_labels = [0] * mask_len + neg_labels
        pos = [0] * mask_len + pos

        if index >= len(self.data):
            user_id = index - len(self.data)
        else:
            user_id = index

        ### get the sequence of similar user
        sim_users = self.sim_users[user_id][:self.sim_user_num]
        sim_seq, sim_positions = [], []
        for sim_user in sim_users:
            meta_seq, meta_positions = self._get_user_seq(sim_user)
            sim_seq.append(meta_seq)
            sim_positions.append(meta_positions)
        
        sim_seq = np.array(sim_seq)
        sim_positions = np.array(sim_positions)

        return np.array(tokens), np.array(labels), np.array(neg_labels), np.array(pos), user_id, sim_seq, sim_positions


    def _get_user_seq(self, user):

        ### get the sequence of required user
        inter = self.data[user]
        seq = np.zeros([self.max_len], dtype=np.int32)
        idx = self.max_len - 1
        for i in reversed(inter[:-1]):
            seq[idx] = i
            idx -= 1
            if idx == -1:
                break

        if len(inter) > self.max_len:
            mask_len = 0
            positions = list(range(1, self.max_len+1))
        else:
            mask_len = self.max_len - (len(inter) - 1)
            positions = list(range(1, len(inter)-1+1))
        
        positions = positions[-self.max_len:]
        positions = [0] * mask_len + positions
        positions = np.array(positions)

        return seq, positions