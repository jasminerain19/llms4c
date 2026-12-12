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
    

def evaluate_seq(model, test_loader, item_num, item_num_B,bucket, item_mapper, topk=10, device="cuda", inter_users=None):
    model.eval()
    total_recall = 0.0
    total_ndcg = 0.0
    total_source_user = 0
    total_nosource_user = 0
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
    cnt = 0
    test_detail=[]
    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Evaluating"):
            batch_target_domain = torch.LongTensor(batch["target_domain"]).to(device)
            eval_mask = (batch_target_domain == 0)
            if torch.sum(eval_mask) == 0:
                continue
            
            seq = torch.stack(batch["seq"]).long().to(device)
            seq=seq.T
            positions = torch.stack(batch["positions"]).long().to(device).T
            # Domain A
            seqA = torch.stack(batch["seqA"]).long().to(device)
            seqA=seqA.T
            positionsA = torch.stack(batch["positionsA"]).long().to(device).T
            # Domain B
            seqB = torch.stack(batch["seqB"]).long().to(device)
            seqB=seqB.T
            positionsB = torch.stack(batch["positionsB"]).long().to(device).T
           
            uid_list = batch["uid"]   
            B = seq.shape[0]
            
            neg = torch.stack(batch["neg"]).long().to(device)
            neg_cands = neg.T
            
            pos = batch["pos"].long().to(device)      
            pos_item=pos.T
        
            item_indices = torch.cat([pos_item.unsqueeze(-1), neg_cands], dim=-1)
            item_indicesA = item_indices.clone()
            item_indicesB = torch.zeros_like(item_indices).to(device)

          
            seq_eval = seq[eval_mask]
            positions_eval = positions[eval_mask]
            seqA_eval = seqA[eval_mask]
            positionsA_eval = positionsA[eval_mask]
            seqB_eval = seqB[eval_mask]
            positionsB_eval = positionsB[eval_mask]
            item_indices_eval = item_indices[eval_mask]
            item_indicesA_eval = item_indicesA[eval_mask]
            item_indicesB_eval = item_indicesB[eval_mask]
            pos_eval = pos_item[eval_mask]
            uid_list_eval = [uid_list[b] for b in range(B) if eval_mask[b].item()]

          

          
            B_eval = seq_eval.shape[0]
            target_domain_model = torch.zeros(B_eval, dtype=torch.long, device=device)

            logits = model.predict(
                seq=seq_eval,
                item_indices=item_indices_eval,
                positions=positions_eval,
                seqA=seqA_eval,
                item_indicesA=item_indicesA_eval,
                positionsA=positionsA_eval,
                seqB=seqB_eval,
                item_indicesB=item_indicesB_eval,
                positionsB=positionsB_eval,
                target_domain=target_domain_model
            )
            
            for b in range(B_eval):
                scores = logits[b]
                target_i = pos_eval[b].item()
                sorted_idx = torch.argsort(scores, descending=True)
                sorted_cand = item_indices_eval[b][sorted_idx]
                rel = [1.0 if x.item() == target_i else 0.0 for x in sorted_cand[:topk]]
                recall = 1.0 if 1.0 in rel else 0.0
                ndcg = ndcg_at_k(rel, k=topk)
                total_recall += recall
                total_ndcg += ndcg
                cnt += 1
                test_detail.append({
                    "uid": uid_list[b],
                    "target_item": item_mapper.decode(target_i),
                    "recall@10": recall,
                    "ndcg@10": ndcg
                })
                raw_id = item_mapper.decode(target_i)
                if bucket is not None:
                    if raw_id in bucket["5-9"]:
                        group1_recall += recall
                        group1_ndcg += ndcg
                        total_group1 += 1
                    elif raw_id in bucket["10-19"]:
                        group2_recall += recall
                        group2_ndcg += ndcg
                        total_group2 += 1
                    else:
                        group3_recall += recall
                        group3_ndcg += ndcg
                        total_group3 += 1
                user = uid_list_eval[b]
                if inter_users is not None and user in inter_users:
                    group_source_recall += recall
                    group_source_ndcg += ndcg
                    total_source_user += 1
                else:
                    group_nosource_recall += recall
                    group_nosource_ndcg += ndcg
                    total_nosource_user += 1
    avg_recall = total_recall / cnt if cnt > 0 else 0.0
    avg_ndcg = total_ndcg / cnt if cnt > 0 else 0.0
    if bucket is not None:
        g1_recall = group1_recall / total_group1 if total_group1 > 0 else 0
        g1_ndcg = group1_ndcg / total_group1 if total_group1 > 0 else 0
        g2_recall = group2_recall / total_group2 if total_group2 > 0 else 0
        g2_ndcg = group2_ndcg / total_group2 if total_group2 > 0 else 0
        g3_recall = group3_recall / total_group3 if total_group3 > 0 else 0
        g3_ndcg = group3_ndcg / total_group3 if total_group3 > 0 else 0
        g_source_recall = group_source_recall / total_source_user if total_source_user > 0 else 0
        g_source_ndcg = group_source_ndcg / total_source_user if total_source_user > 0 else 0
        g_nosource_recall = group_nosource_recall / total_nosource_user if total_nosource_user > 0 else 0
        g_nosource_ndcg = group_nosource_ndcg / total_nosource_user if total_nosource_user > 0 else 0
        print(f"【group1 5-9】recall10:{g1_recall:.4f}, ndcg10:{g1_ndcg:.4f} | samples={total_group1}")
        print(f"【group2 10-19】recall10:{g2_recall:.4f}, ndcg10:{g2_ndcg:.4f} | samples={total_group2}")
        print(f"【source group】recall10:{g_source_recall:.4f}, ndcg10:{g_source_ndcg:.4f} | samples={total_source_user}")
        print(f"【no source group】recall10:{g_nosource_recall:.4f}, ndcg10:{g_nosource_ndcg:.4f} | samples={total_nosource_user}")
    return avg_recall, avg_ndcg,test_detail
