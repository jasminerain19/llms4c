
import torch
import torch.nn as nn
import torch.nn.functional as F
import pickle
import numpy as np
import random
class PointWiseFeedForward(torch.nn.Module):
    def __init__(self, hidden_units, dropout_rate):

        super(PointWiseFeedForward, self).__init__()

        self.conv1 = torch.nn.Conv1d(hidden_units, hidden_units, kernel_size=1)
        self.dropout1 = torch.nn.Dropout(p=dropout_rate)
        self.relu = torch.nn.ReLU()
        self.conv2 = torch.nn.Conv1d(hidden_units, hidden_units, kernel_size=1)
        self.dropout2 = torch.nn.Dropout(p=dropout_rate)

    def forward(self, inputs):
        outputs = self.dropout2(self.conv2(self.relu(self.dropout1(self.conv1(inputs.transpose(-1, -2))))))
        outputs = outputs.transpose(-1, -2) # as Conv1D requires (N, C, Length)
        outputs = outputs+inputs
        return outputs
class SASRecBackbone(nn.Module):

    def __init__(self, device, args) -> None:
        
        super().__init__()

        self.dev = device
        self.attention_layernorms = torch.nn.ModuleList() # to be Q for self-attention
        self.attention_layers = torch.nn.ModuleList()
        self.forward_layernorms = torch.nn.ModuleList()
        self.forward_layers = torch.nn.ModuleList()

        self.last_layernorm = torch.nn.LayerNorm(args.hidden_size, eps=1e-8)

        for _ in range(args.trm_num):
            new_attn_layernorm = torch.nn.LayerNorm(args.hidden_size, eps=1e-8)
            self.attention_layernorms.append(new_attn_layernorm)

            new_attn_layer =  torch.nn.MultiheadAttention(args.hidden_size,
                                                            args.num_heads,
                                                            args.dropout_rate)
            self.attention_layers.append(new_attn_layer)

            new_fwd_layernorm = torch.nn.LayerNorm(args.hidden_size, eps=1e-8)
            self.forward_layernorms.append(new_fwd_layernorm)

            new_fwd_layer = PointWiseFeedForward(args.hidden_size, args.dropout_rate)
            self.forward_layers.append(new_fwd_layer)

    
    def forward(self, seqs, log_seqs):

        #timeline_mask = torch.BoolTensor(log_seqs == 0).to(self.dev)
        timeline_mask = (log_seqs == 0)
        seqs = seqs*(~timeline_mask.unsqueeze(-1)) # broadcast in last dim

        tl = seqs.shape[1] # time dim len for enforce causality
        attention_mask = ~torch.tril(torch.ones((tl, tl), dtype=torch.bool, device=self.dev))

        for i in range(len(self.attention_layers)):
            seqs = torch.transpose(seqs, 0, 1)
            Q = self.attention_layernorms[i](seqs)
            mha_outputs, _ = self.attention_layers[i](Q, seqs, seqs,  attn_mask=attention_mask)
            seqs = Q + mha_outputs
            seqs = torch.transpose(seqs, 0, 1)

            seqs = self.forward_layernorms[i](seqs)
            seqs = self.forward_layers[i](seqs)
            seqs *=  ~timeline_mask.unsqueeze(-1)

        log_feats = self.last_layernorm(seqs) # (U, T, C) -> (U, -1, C)

        return log_feats
class BaseSeqModel(nn.Module):

    def __init__(self, user_num, item_num, device, args) -> None:
        
        super().__init__()

        self.user_num = user_num
        self.item_num = item_num
        self.dev = device
        self.freeze_modules = []
        self.filter_init_modules = []    # all modules should be initialized

    
    def _freeze(self):
        
        for name, param in self.named_parameters():
            try:
                flag = False    
                for fm in self.freeze_modules:
                    if fm in name:  # if the param in freeze_modules, freeze it
                        flag = True
                if flag:
                    param.requires_grad = False
            except:
                pass


    def _init_weights(self):
        
        for name, param in self.named_parameters():
            try:
                flag = True     # denote initialize this param 
                for fm in self.filter_init_modules:
                    if fm in name:  # if the param in filter_modules, do not initialize
                        flag = False    
                if flag:
                    nn.init.xavier_normal_(param.data)
            except:
                pass


    def _get_embedding(self, log_seqs):

        raise NotImplementedError("The function for sequence embedding is missed")
class SASRec(BaseSeqModel):
    
    def __init__(self, user_num, item_num, device, args):
        
        super(SASRec, self).__init__(user_num, item_num, device, args)

        # self.user_num = user_num
        # self.item_num = item_num
        # self.dev = device

        self.item_emb = torch.nn.Embedding(self.item_num+1, args.hidden_size, padding_idx=0)
        self.pos_emb = torch.nn.Embedding(args.max_len+100, args.hidden_size) # TO IMPROVE
        self.emb_dropout = torch.nn.Dropout(p=args.dropout_rate)

        self.backbone = SASRecBackbone(device, args)

        self.loss_func = torch.nn.BCEWithLogitsLoss()

        # self.filter_init_modules = []
        self._init_weights()

    
    def _get_embedding(self, log_seqs):

        item_seq_emb = self.item_emb(log_seqs)

        return item_seq_emb


    def log2feats(self, log_seqs, positions):
        '''Get the representation of given sequence'''
        seqs = self._get_embedding(log_seqs)
        seqs *= self.item_emb.embedding_dim ** 0.5
        seqs += self.pos_emb(positions.long())
        seqs = self.emb_dropout(seqs)

        log_feats = self.backbone(seqs, log_seqs)

        return log_feats


    def forward(self, 
                seq, 
                pos, 
                neg, 
                positions): # for training        
        '''Used to calculate pos and neg logits for loss'''
        log_feats = self.log2feats(seq, positions) # (bs, max_len, hidden_size)
        log_feats = log_feats[:, -1, :].unsqueeze(1) # (bs,1, hidden_size)

        pos_embs = self._get_embedding(pos.unsqueeze(1)) # (bs, 1, hidden_size)
        neg_embs = self._get_embedding(neg) # (bs, neg_num, hidden_size)

        pos_logits = torch.mul(log_feats, pos_embs).sum(dim=-1) # (bs, 1)
        neg_logits = torch.mul(log_feats, neg_embs).sum(dim=-1) # (bs, neg_num)

        pos_labels, neg_labels = torch.ones(pos_logits.shape, device=self.dev), torch.zeros(neg_logits.shape, device=self.dev)
        # indices = (seq != 0)    # do not calculate the padding units
        pos_loss, neg_loss = self.loss_func(pos_logits, pos_labels), self.loss_func(neg_logits, neg_labels)

        loss = pos_loss + neg_loss

        return loss # loss


    def predict(self,
                seq, 
                item_indices, 
                positions,
                **kwargs): # for inference
        '''Used to predict the score of item_indices given log_seqs'''
        log_feats = self.log2feats(seq, positions) # user_ids hasn't been used yet
        final_feat = log_feats[:, -1, :] # only use last QKV classifier, a waste
        item_embs = self._get_embedding(item_indices) # (U, I, C)
        logits = item_embs.matmul(final_feat.unsqueeze(-1)).squeeze(-1)

        return logits # preds # (U, I)
    

    def get_user_emb(self,
                     seq,
                     positions,
                     **kwargs):
        log_feats = self.log2feats(seq, positions) # user_ids hasn't been used yet
        final_feat = log_feats[:, -1, :] # only use last QKV classifier, a waste
        
        return final_feat



class SASRec_seq(SASRec):

    def __init__(self, user_num, item_num, device, args):

        super().__init__(user_num, item_num, device, args)


    def forward(self, 
                seq, 
                pos, 
                neg, 
                positions,
                **kwargs):
        log_feats = self.log2feats(seq, positions)  # [B, L, H]
        final_feat = log_feats[:, -1, :].clone()  
        final_feat_adv = log_feats[:, -1, :].clone()
        pos_embs = self._get_embedding(pos)  # [B, H]
        neg_embs = self._get_embedding(neg) # [B, num_neg, H]
          
        pos_logits = (final_feat * pos_embs).sum(dim=-1)
        neg_logits = (final_feat.unsqueeze(1)  * neg_embs).sum(dim=-1)

        pos_labels, neg_labels = torch.ones(pos_logits.shape, device=self.dev), torch.zeros(neg_logits.shape, device=self.dev)
        pos_loss = self.loss_func(pos_logits, pos_labels)
        neg_loss = self.loss_func(neg_logits, neg_labels)
        loss = pos_loss + neg_loss


        return loss,final_feat_adv
class SASRecPLUS(SASRec_seq):

    def __init__(self, user_num, item_num, device, args):

        super().__init__(user_num, item_num, device, args)
            

    
    
    

    

class Contrastive_Loss2(nn.Module):

    def __init__(self, tau=1) -> None:
        super().__init__()

        self.temperature = tau


    def forward(self, X, Y):
        
        logits = (X @ Y.T) / self.temperature
        X_similarity = Y @ Y.T
        Y_similarity = X @ X.T
        targets = F.softmax(
            (X_similarity + Y_similarity) / 2 * self.temperature, dim=-1
        )
        X_loss = self.cross_entropy(logits, targets, reduction='none')
        Y_loss = self.cross_entropy(logits.T, targets.T, reduction='none')
        loss =  (Y_loss + X_loss) / 2.0 # shape: (batch_size)
        return loss.mean()
    

    def cross_entropy(self, preds, targets, reduction='none'):

        log_softmax = nn.LogSoftmax(dim=-1)
        loss = (-targets * log_softmax(preds)).sum(1)
        if reduction == "none":
            return loss
        elif reduction == "mean":
            return loss.mean()
    

class GradientReversalLayer(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.neg() * ctx.alpha, None
def grad_reverse(x, alpha=0.5):
    return GradientReversalLayer.apply(x, alpha)
class DomainDiscriminator(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        
        self.net = nn.Sequential(
            nn.Linear(hidden_dim*2, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.4),   
            nn.Linear(hidden_dim // 2, hidden_dim //4),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(hidden_dim //4, 2)
        )
       
    def forward(self, user_feature):
        return self.net(user_feature)
class DomainDiscriminator_SPEC(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        
        self.net = nn.Sequential(
    nn.Linear(hidden_dim*2, hidden_dim // 12),
    nn.ReLU(),
    nn.Dropout(0.75),
    nn.Linear(hidden_dim // 12, 2)
)
    def forward(self, user_feature):
        return self.net(user_feature)

#源域和目标域分开吧
class LLMEmbSASRec(SASRecPLUS):

    def __init__(self, inter_users,user_num, item_num,source_user_num,source_item_num,device, args):
       
        super().__init__(user_num, item_num, device, args)
     
        # srs_item_emb = np.insert(srs_item_emb, 0, values=np.zeros((1, srs_item_emb.shape[1])), axis=0)
        #======================share_user_emb===========================
        self.inter_users=inter_users
        #第一个为padding
        self.share_user_emb = torch.nn.Embedding(len(self.inter_users)+1, args.hidden_size,padding_idx=0) # TO IMPROVE
        self.filter_init_modules.append("share_user_emb")
        self.uid2inter_idx = {uid: idx+1 for idx, uid in enumerate(sorted(self.inter_users))}
        user_list = sorted(inter_users) 
        rng = random.Random(args.seed)  
        shuffled_users = user_list.copy()
        rng.shuffle(shuffled_users)
        #每一个inter—user的uid的id并不相同
        self.uid2inter_shuffle_idx= {uid: idx+1 for idx, uid in enumerate(shuffled_users)}
        #================from source domain part1==========================
        #================from source domain part1==========================
        srs_item_emb = pickle.load(open(args.source_item_sasrec_path, "rb"))

        self.srs_emb = nn.Embedding.from_pretrained(torch.Tensor(srs_item_emb))
        
        self.srs_emb.weight.requires_grad = False
    
        self.align_loss_func = Contrastive_Loss2(args.tau)
        self.alpha = args.alpha
        self.filter_init_modules.append("srs_emb")
        #================from source domain part2==========================

        self.hidden_size = args.hidden_size
        llm_item_emb = pickle.load(open(args.llm_path_pca_source_share, "rb"))
        self.item_emb = nn.Embedding.from_pretrained(torch.Tensor(llm_item_emb), padding_idx=0)
        if args.freeze_emb:
            self.item_emb.weight.requires_grad = False
        else:
            self.item_emb.weight.requires_grad = True
        self.filter_init_modules.append("item_emb")
        #================from source domain part3==========================

        self.source_pos_emb = torch.nn.Embedding(args.max_len+100, args.hidden_size) # TO IMPROVE
        self.source_emb_dropout = torch.nn.Dropout(p=args.dropout_rate)

        self.source_backbone = SASRecBackbone(device, args)
        #================from target domain part1==========================
        target_srs_item_emb = pickle.load(open(args.item_sasrec_path, "rb"))

        self.target_srs_emb = nn.Embedding.from_pretrained(torch.Tensor(target_srs_item_emb))
        
        self.target_srs_emb.weight.requires_grad = False
    
        self.target_align_loss_func = Contrastive_Loss2(args.tau)
        self.target_alpha = args.alpha
        self.filter_init_modules.append("target_srs_emb")
        #================from target domain part2==========================

        target_llm_item_emb = pickle.load(open(args.llm_path_pca_share, "rb"))
        
        self.target_item_emb = nn.Embedding.from_pretrained(torch.Tensor(target_llm_item_emb), padding_idx=0)
        if args.freeze_emb:
            self.target_item_emb.weight.requires_grad = False
        else:
            self.target_item_emb.weight.requires_grad = True
        self.filter_init_modules.append("target_item_emb")
        #================special part==========================
        self.device=device
        

        self.adapter = nn.Sequential(
            nn.Linear(llm_item_emb.shape[1], int(llm_item_emb.shape[1] / 2)),
            nn.Linear(int(llm_item_emb.shape[1] / 2), args.hidden_size)
        )
        self.source_adapter = nn.Sequential(
            nn.Linear(llm_item_emb.shape[1], int(llm_item_emb.shape[1] / 2)),
            nn.Linear(int(llm_item_emb.shape[1] / 2), args.hidden_size)
        )
        self.share_adapter= nn.Sequential(
            nn.Linear(llm_item_emb.shape[1], int(llm_item_emb.shape[1] / 2)),
            nn.Linear(int(llm_item_emb.shape[1] / 2), args.hidden_size)
        )
        self.gate_net = nn.Sequential(
            nn.Linear(llm_item_emb.shape[1], args.hidden_size//2),
            nn.ReLU(),
            #或者开到0.5
            nn.Dropout(0.3),
            nn.Linear(args.hidden_size//2, 1),
            nn.Sigmoid()
        )
      

        self.source_gate_net = nn.Sequential(
            nn.Linear(llm_item_emb.shape[1], args.hidden_size//2),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(args.hidden_size//2, 1),
            nn.Sigmoid()
        )
     
        self._init_weights()
        with torch.no_grad():
            self.share_user_emb.weight[0].fill_(0.0)
            self.share_user_emb.weight[0].requires_grad = False
    def _get_embedding(self, log_seqs,domain):
        if domain=='target':
            item_seq_emb = self.target_item_emb(log_seqs)
            item_special_seq_emb = self.adapter(item_seq_emb)
            item_share_seq_emb=self.share_adapter(item_seq_emb)
            
            # target_item_seq = torch.cat([item_special_seq_emb, item_share_seq_emb],dim=-1)
            g=self.gate_net(item_seq_emb)
            item_seq_emb_final=(1-g)*item_share_seq_emb+g*item_special_seq_emb
           

        else:
            item_seq_emb = self.item_emb(log_seqs)
            item_special_seq_emb = self.source_adapter(item_seq_emb)
            item_share_seq_emb=self.share_adapter(item_seq_emb)
            # source_item_seq = torch.cat([item_special_seq_emb, item_share_seq_emb], dim=-1)
            g=self.source_gate_net(item_seq_emb)
            item_seq_emb_final=(1-g)*item_share_seq_emb+g*item_special_seq_emb
           
        return item_seq_emb_final,g
    def log2feats(self, log_seqs, positions,domain):
        '''Get the representation of given sequence'''
        if domain=='target':
            seqs,g = self._get_embedding(log_seqs,domain)
            seqs *= self.hidden_size ** 0.5
            seqs += self.pos_emb(positions.long())
            seqs = self.emb_dropout(seqs)
    
            log_feats = self.backbone(seqs, log_seqs)
        else:
            seqs,g = self._get_embedding(log_seqs,domain)
            seqs *= self.hidden_size ** 0.5
            seqs += self.source_pos_emb(positions.long())
            seqs = self.source_emb_dropout(seqs)
    
            log_feats = self.source_backbone(seqs, log_seqs)
        #=======================共享backbone=
            # log_feats = self.backbone(seqs, log_seqs)
        return log_feats
    def forward(self, 
                uid,
                suid,
                seq, 
                pos, 
                neg, 
                positions,
                source_seq, 
                source_pos, 
                source_neg, 
                source_positions,
             
                **kwargs):
        
      
        # get align loss
        #target_main_loss==============================
        log_feats = self.log2feats(seq, positions,'target')  # [B, L, H]
        tgt_batch_full = log_feats[:, -1, :].clone() # only use last QKV classifier, a waste
        source_log_feats = self.log2feats(source_seq, source_positions,'source')  # [B, L, H]
        source_batch_full = source_log_feats[:, -1, :].clone() # only use last QKV classifier, a waste
        
        idx = []
        for u in uid:
            idx.append(self.uid2inter_idx.get(u, 0))
        share_tgt_user = self.share_user_emb(torch.LongTensor(idx).to(self.device))

        tgt_user_emb=tgt_batch_full+share_tgt_user
       
        
        src_idx = []
        for u in suid:
            #非共享拿到的还是0，源域拿到的和目标id不一致
            src_idx.append(self.uid2inter_shuffle_idx.get(u, 0))
        share_src_user = self.share_user_emb(torch.LongTensor(src_idx).to(self.device))
        
        
        src_user_emb=source_batch_full+share_src_user
     
       #this is item
        pos_embs,g_tgt = self._get_embedding(pos,'target')  # [B, H]
        neg_embs,g = self._get_embedding(neg,'target') # [B, num_neg, H]
          
        pos_logits = (tgt_user_emb * pos_embs).sum(dim=-1)
        neg_logits = (tgt_user_emb.unsqueeze(1)  * neg_embs).sum(dim=-1)

        pos_labels, neg_labels = torch.ones(pos_logits.shape, device=self.dev), torch.zeros(neg_logits.shape, device=self.dev)
        
        pos_loss = self.loss_func(pos_logits, pos_labels)
        neg_loss = self.loss_func(neg_logits, neg_labels)
               
        loss = pos_loss + neg_loss
        #=========target_loss=========================
        target_srs_embs = self.target_srs_emb(pos)
        
    
        
        print(f"g_tgt mean: {g_tgt.detach().mean().item():.4f}")
        target_align_loss = self.target_align_loss_func(target_srs_embs, pos_embs)

        loss += self.alpha * target_align_loss
        #===========
         #source_main_loss==============================
       
       #this is item
        source_pos_embs,g = self._get_embedding(source_pos,'source')  # [B, H]
        source_neg_embs,g = self._get_embedding(source_neg,'source') # [B, num_neg, H]
          
        source_pos_logits = (src_user_emb * source_pos_embs).sum(dim=-1)
        source_neg_logits = (src_user_emb.unsqueeze(1)  * source_neg_embs).sum(dim=-1)

        source_pos_labels, source_neg_labels = torch.ones(source_pos_logits.shape, device=self.dev), torch.zeros(source_neg_logits.shape, device=self.dev)
        
        # loss_no_share=0.0
        # loss_share=0.0

        # for cont,u in enumerate(suid):
        #     if u in self.inter_users:
                
        #         pos_loss = self.loss_func(source_pos_logits[cont], source_pos_labels[cont])
        #         neg_loss = self.loss_func(source_neg_logits[cont], source_neg_labels[cont])
        #         loss_share+=pos_loss + neg_loss
               
        #     else:
        #         pos_loss = self.loss_func(source_pos_logits[cont], source_pos_labels[cont])
        #         neg_loss = self.loss_func(source_neg_logits[cont], source_neg_labels[cont])
        #         loss_no_share+=pos_loss+ neg_loss
        source_pos_loss = self.loss_func(source_pos_logits, source_pos_labels)
        source_neg_loss = self.loss_func(source_neg_logits, source_neg_labels)
               
        source_loss = source_pos_loss + source_neg_loss
        
        
        #=========target_loss=========================
        #=========source_loss=========================
        source_srs_embs = self.srs_emb(source_pos)
        
        #用到了预测，没有用到对齐
        source_llm_embs,g_src = self._get_embedding(source_pos,'source')
        print(f"g_src mean: {g_src.detach().mean().item():.4f}")
        # source_align_loss = self.align_loss_func(source_srs_embs, source_llm_embs)

        # source_loss += self.alpha * source_align_loss

        source_align_loss=0.0
        return loss,loss-self.alpha * target_align_loss,target_align_loss,source_loss,source_loss-self.alpha * source_align_loss,source_align_loss
