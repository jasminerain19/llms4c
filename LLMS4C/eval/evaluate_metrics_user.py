# ========= NDCG@k / Recall@k 
import math
import torch
from tqdm import tqdm
def ndcg_at_k(relevance_list, k=10):
    dcg = 0.0
    idcg = 0.0
    for i in range(min(k, len(relevance_list))):
        rel = relevance_list[i]
        dcg += rel / math.log2(i + 2)
    idcg = 1.0 / math.log2(2)
    return dcg / idcg if idcg > 0 else 0.0
    
def evaluate_seq(model, test_loader, item_num, bucket,item_mapper,topk=10, device="cuda",is_Target=False,inter_users=None):
    model.eval()
    total_recall = 0.0
    total_ndcg = 0.0
    group1_recall = 0.0
    group1_ndcg = 0.0
    group2_recall = 0.0
    group2_ndcg = 0.0
    group3_recall = 0.0
    group3_ndcg = 0.0

    group_source_recall=0.0
    group_source_ndcg=0.0
    group_nosource_recall=0.0
    group_nosource_ndcg=0.0

    total_group1=0.0
    total_group2=0.0
    total_group3=0.0
    total_group4=0.0
    total_group5=0.0
    g_group1=0.0
    g_group2=0.0
    g_group3=0.0
    group1_avg_g=0.0
    group2_avg_g=0.0
    cnt = 0
    test_detail=[]
    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Evaluating"):
            seq = torch.stack(batch["seq"]).long().to(device)
            seq=seq.T
            pos = torch.LongTensor(batch["pos"]).to(device)
            
            neg_candidates = torch.stack(batch["neg_candidates"]).long().to(device)
            neg_candidates=neg_candidates.T
            #B batch_size
            B = seq.shape[0]
            positions = torch.stack(batch["positions"]).long().to(device).T
            user_list_valid=[]
            uid=batch["uid"]
            if is_Target==True:
               
              

                log_feats = model.log2feats(seq, positions,'target')#【B,L,D】
                user_list_valid = inter_users
                user_emb = log_feats[:,-1,:].clone()
                idx = []
                for u in uid:
                    idx.append(model.uid2inter_idx.get(u, 0))
                share_tgt_user = model.share_user_emb(torch.LongTensor(idx).to(device))
               
                user_emb=user_emb+share_tgt_user
            else:
             
                log_feats = model.log2feats(seq, positions)#【B,L,D】
                user_list_valid = inter_users
                user_emb = log_feats[:,-1,:]
            

            for b in range(B):
                u_e = user_emb[b]#[1,D]
                target_i = pos[b]
                
                cand_all = torch.cat([target_i.unsqueeze(0), neg_candidates[b]])
                if is_Target==True:
                    cand_emb,g = model._get_embedding(cand_all,'target')#[N,1,D]
                    g_target=g[0]
                else:
                    cand_emb = model._get_embedding(cand_all)#[N,1,D]
                scores = torch.sum(u_e.unsqueeze(0) * cand_emb, dim=-1)
                sorted_idx = torch.argsort(scores, descending=True)
                sorted_cand = cand_all[sorted_idx]
                rel = [1.0 if x == target_i else 0.0 for x in sorted_cand[:topk]]
                recall = 1.0 if 1.0 in rel else 0.0
                
                ndcg = ndcg_at_k(rel, k=topk)
                total_recall += recall
                total_ndcg += ndcg
                cnt +=1
                test_detail.append({
                    "uid": uid[b],
                    "target_item": item_mapper.decode(target_i),
                    "recall@10": recall,
                    "ndcg@10": ndcg
                })
                if bucket is not None:
                    if item_mapper.decode(target_i) in bucket["5-9"]:
                        group1_recall += recall
                        group1_ndcg += ndcg
                        total_group1+=1
                        if is_Target==True:
                            g_group1+=g_target
                    elif item_mapper.decode(target_i) in bucket["10-19"]:
                        group2_recall += recall
                        group2_ndcg += ndcg
                        total_group2+=1
                        if is_Target==True:
                            g_group2+=g_target
                    else:
                        group3_recall += recall
                        group3_ndcg += ndcg
                        total_group3+=1
                        if is_Target==True:
                            g_group3+=g_target
               
                user=uid[b]
                if user in user_list_valid:
                    group_source_recall += recall
                    group_source_ndcg += ndcg
                    total_group4+=1
                else:
                    group_nosource_recall += recall
                    group_nosource_ndcg += ndcg
                    total_group5+=1
                
    avg_recall = total_recall / cnt if cnt>0 else 0.0
    avg_ndcg = total_ndcg / cnt if cnt>0 else 0.0
    if bucket is not None:
        
        group1_avg_recall10 = group1_recall / total_group1 if total_group1 > 0 else 0.0
        group1_avg_ndcg10 = group1_ndcg / total_group1 if total_group1 > 0 else 0.0
        group2_avg_recall10 = group2_recall / total_group2 if total_group2 > 0 else 0.0
        group2_avg_ndcg10 = group2_ndcg / total_group2 if total_group2 > 0 else 0.0
        
        group4_avg_recall10 = group_source_recall / total_group4 if total_group4 > 0 else 0.0
        group4_avg_ndcg10 = group_source_ndcg / total_group4 if total_group4 > 0 else 0.0
        
        group5_avg_recall10 = group_nosource_recall / total_group5 if total_group5 > 0 else 0.0
        group5_avg_ndcg10 = group_nosource_ndcg / total_group5 if total_group5 > 0 else 0.0


        group1_avg_g=g_group1/total_group1 if total_group1 > 0 else 0.0
        group2_avg_g=g_group2/total_group2 if total_group2 > 0 else 0.0

        print(f"【group1 5-9】recall10:{group1_avg_recall10:.4f}, ndcg10:{group1_avg_ndcg10:.4f},g_mean:{group1_avg_g}")
        print(f"【group2 10-19】recall10:{group2_avg_recall10:.4f}, ndcg10:{group2_avg_ndcg10:.4f},g_mean:{group2_avg_g}")

        print(f"【source group】recall10:{group4_avg_recall10:.4f}, ndcg10:{group4_avg_ndcg10:.4f}")
        print(f"【no source group】recall10:{group5_avg_recall10:.4f}, ndcg10:{group5_avg_ndcg10:.4f}")

    
    return avg_recall, avg_ndcg,test_detail