import argparse

def get_args():
    parser = argparse.ArgumentParser()
    ## random seed
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split_seed", type=int, default=42)

    #data_path
  
    parser.add_argument("--SOURCE_REVIEWS_PATH", type=str, default="/home/featurize/work/Video_Games_5.json")
    parser.add_argument("--SOURCE_META_PATH", type=str, default="/home/featurize/work/meta_Video_Games.json")
    parser.add_argument("--TARGET_REVIEWS_PATH", type=str, default="/home/featurize/work/CDs_and_Vinyl_5.json")
    parser.add_argument("--TARGET_META_PATH", type=str, default="/home/featurize/work/meta_CDs_and_Vinyl.json")

    parser.add_argument("--dataset_meta_path", type=str, default="dataset_process.pkl")
    parser.add_argument("--target_val_path", type=str, default="target_val_candidate_99neg.pkl")
    parser.add_argument("--target_test_path", type=str, default="target_test_candidate_99neg.pkl")
    parser.add_argument("--source_val_path", type=str, default="source_val_candidate_99neg.pkl")


    # model
    parser.add_argument("--hidden_size", type=int, default=128)
    parser.add_argument("--max_seq_len", type=int, default=200)
    parser.add_argument("--max_len", type=int, default=200)
    parser.add_argument("--dropout_rate", type=float, default=0.5)
    parser.add_argument("--num_blocks", type=int, default=2)
    parser.add_argument("--num_heads", type=int, default=1)
    parser.add_argument("--trm_num", type=int, default=2)

    # llm embedding
    parser.add_argument("--llm_path_pca_share", type=str, default="save_item_pca_filter_2.pkl")
    parser.add_argument("--llm_path_pca_source_share", type=str, default="save_source_item_pca_filter.pkl")
    
    parser.add_argument("--save_llm_origin_path", type=str, default="save_item.pkl")
    parser.add_argument("--save_llm_origin_source_path", type=str, default="save_source_item.pkl")
    parser.add_argument("--save_llm_path", type=str, default="/home/featurize/work/Qwen2.5/Qwen2.5-7B-Instruct")
    parser.add_argument("--llm_path_pca", type=str, default="save_item_pca_origin.pkl")
    parser.add_argument("--source_llm_path_pca", type=str, default="save_source_item_pca_origin.pkl")

    parser.add_argument("--source_llm_origin_path", type=str, default="save_source_llm.pkl")

    
    
    parser.add_argument("--freeze_emb", type=bool,default=True)

    parser.add_argument("--item_sasrec_path", type=str, default="save_item_sasrec_2.pkl")
    parser.add_argument("--source_item_sasrec_path", type=str, default="save_source_item_sasrec_filter_2.pkl")
    # contrastive & adversarial
    parser.add_argument("--tau", type=float, default=2.0)
    parser.add_argument("--alpha", type=float, default=1e-2)


    # training
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--epoch", type=int, default=100)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--lambda_src", type=float, default=1.0)


    args = parser.parse_args()
    return args