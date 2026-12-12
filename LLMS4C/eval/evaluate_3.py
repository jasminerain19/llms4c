
import math
import torch
from tqdm import tqdm
import random

def ndcg_at_k_single(rank_pos, k=10):
    if rank_pos > k:
        return 0.0
    dcg = 1.0 / math.log2(rank_pos + 1)
    idcg = 1.0 / math.log2(2)
    return dcg / idcg
def evaluate_pop_baseline(test_loader, item_count, bucket, item_mapper, topk=10, is_Target=False, inter_users=None, baseline_type="pop"):

    total_recall = 0.0
    total_ndcg = 0.0
    group1_recall = 0.0
    group1_ndcg = 0.0
    group2_recall = 0.0
    group2_ndcg = 0.0
    group3_recall = 0.0
    group3_ndcg = 0.0

    group_source_recall = 0.0
    group_source_ndcg = 0.0
    group_nosource_recall = 0.0
    group_nosource_ndcg = 0.0

    total_group1 = 0.0
    total_group2 = 0.0
    total_group3 = 0.0
    total_group4 = 0.0
    total_group5 = 0.0
    g_group1=0.0
    g_group2=0.0
    g_group3=0.0
    group1_avg_g=0.0
    group2_avg_g=0.0
    cnt = 0
    test_detail = []

    rng = random.Random(42)

    for batch in tqdm(test_loader, desc=f"Evaluating {baseline_type}"):
        seq = torch.stack(batch["seq"]).long()
        seq = seq.T
        pos = torch.LongTensor(batch["pos"])
        neg_candidates = torch.stack(batch["neg_candidates"]).long()
        neg_candidates = neg_candidates.T
        B = seq.shape[0]
        uid = batch["uid"]

        for b in range(B):
            target_i = pos[b]
         
            cand_all = torch.cat([target_i.unsqueeze(0), neg_candidates[b]])
            cand_list = cand_all.tolist()
            if baseline_type == "random":
                score_dict = {iid: 0.5 for iid in cand_list}
            #
            elif baseline_type == "pop":
                score_dict = {iid: item_count.get(iid, 0) for iid in cand_list}
            elif baseline_type == "invpop":
                score_dict = {iid: 1.0 / (item_count.get(iid, 0) + 1e-6) for iid in cand_list}
           
            sorted_cand = sorted(cand_list, key=lambda x: score_dict[x], reverse=True)
            s_target = score_dict[target_i.item()]
            begin = 0  
            t = 0   #
            for iid in cand_list:
                s = score_dict[iid]
                if s > s_target:
                    begin += 1
                elif math.isclose(s, s_target):
                    t += 1

           
            start_rank = begin + 1
            end_rank = begin + t
            recall_sum = 0.0
            ndcg_sum = 0.0
            for r in range(start_rank, end_rank + 1):
                if r <= topk:
                    recall_sum += 1.0
                ndcg_sum += ndcg_at_k_single(r, k=topk)
            exp_recall = recall_sum / t
            exp_ndcg = ndcg_sum / t

            total_recall += exp_recall
            total_ndcg += exp_ndcg
           
            cnt += 1
            test_detail.append({
                    "uid": uid[b],
                    "target_item": item_mapper.decode(target_i),
                    "recall@10": exp_recall,
                    "ndcg@10": exp_ndcg
                })
            if bucket is not None:
                if item_mapper.decode(target_i) in bucket["5-9"]:
                    group1_recall += exp_recall
                    group1_ndcg += exp_ndcg
                    total_group1+=1
                    if is_Target==True:
                        g_group1+=g_target
                elif item_mapper.decode(target_i) in bucket["10-19"]:
                    group2_recall += exp_recall
                    group2_ndcg += exp_ndcg
                    total_group2+=1
                    if is_Target==True:
                        g_group2+=g_target
                else:
                    group3_recall += exp_recall
                    group3_ndcg += exp_ndcg
                    total_group3+=1
                    if is_Target==True:
                        g_group3+=g_target
           
            user=uid[b]
            if user in inter_users:
                group_source_recall += exp_recall
                group_source_ndcg += exp_ndcg
                total_group4+=1
            else:
                group_nosource_recall += exp_recall
                group_nosource_ndcg += exp_ndcg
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
