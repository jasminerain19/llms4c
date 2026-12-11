import argparse

def get_args():
    parser = argparse.ArgumentParser()
    ## random seed
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split_seed", type=int, default=42)

    #data_path
  
    parser.add_argument("--SOURCE_REVIEWS_PATH", type=str, default="/home/featurize/work/Movies_and_TV_5.json")
    parser.add_argument("--SOURCE_META_PATH", type=str, default="/home/featurize/work/meta_Movies_and_TV.json")
    parser.add_argument("--TARGET_REVIEWS_PATH", type=str, default="/home/featurize/work/CDs_and_Vinyl_5.json")
    parser.add_argument("--TARGET_META_PATH", type=str, default="/home/featurize/work/meta_CDs_and_Vinyl.json")

    parser.add_argument("--dataset_meta_path", type=str, default="dataset_process_movie_and_cd.pkl")
    # parser.add_argument("--target_val_path", type=str, default="target_val_candidate_99neg_fentong.pkl")
    # parser.add_argument("--target_test_path", type=str, default="target_test_candidate_99neg_fentong.pkl")
    parser.add_argument("--target_val_path", type=str, default="target_val_candidate_99neg_movie_and_cd.pkl")
    parser.add_argument("--target_test_path", type=str, default="target_test_candidate_99neg_movie_and_cd.pkl")
    parser.add_argument("--source_val_path", type=str, default="source_val_candidate_99neg_movie_and_cd.pkl")


    # model
    parser.add_argument("--hidden_size", type=int, default=128)
    parser.add_argument("--max_seq_len", type=int, default=200)
    parser.add_argument("--dropout_rate", type=float, default=0.5)
    parser.add_argument("--num_blocks", type=int, default=2)
    parser.add_argument("--num_heads", type=int, default=1)
    parser.add_argument("--trm_num", type=int, default=2)

    # llm embedding
    parser.add_argument("--llm_path_pca_share", type=str, default="save_item_pca_filter_2_movie_and_cd.pkl")
    parser.add_argument("--llm_path_pca_source_share", type=str, default="save_source_item_pca_filter_2_movie_and_cd.pkl")
    
    parser.add_argument("--save_llm_origin_path", type=str, default="save_item_movie_and_cd.pkl")
    parser.add_argument("--save_llm_origin_source_path", type=str, default="save_source_item_movie_and_cd.pkl")
    parser.add_argument("--save_llm_path", type=str, default="/home/featurize/work/Qwen2.5/Qwen2.5-7B-Instruct")
    parser.add_argument("--llm_path_pca", type=str, default="save_item_pca_origin_movie_and_cd.pkl")
    

    parser.add_argument("--item_sasrec_path", type=str, default="save_item_sasrec_2_movie_and_cd.pkl")
    parser.add_argument("--source_item_sasrec_path", type=str, default="save_source_item_sasrec_filter_2_movie_and_cd.pkl")

    parser.add_argument("--llm_emb_file_A", type=str, default="itm_emb_np_A_pca128.pkl")
    parser.add_argument("--llm_emb_file_B", type=str, default="itm_emb_np_B_pca128.pkl")
    parser.add_argument("--llm_emb_file_ALL", type=str, default="itm_emb_np_all.pkl")
    
    parser.add_argument("--llm_user_emb", type=str, default="usr_profile_emb.pkl")
    parser.add_argument("--aug",
                        default=False,
                        action="store_true",
                        help="whether augment the sequence data")
    parser.add_argument("--aug_seq",
                        default=False,
                        action="store_true",
                        help="whether use the augmented data")
    parser.add_argument("--aug_seq_len",
                        default=0,
                        type=int,
                        help="the augmented length for each sequence")
    parser.add_argument("--aug_file",
                        default="inter",
                        type=str,
                        help="the augmentation file name")
    parser.add_argument("--freeze_emb",
                        default=True,
                        type=bool,
                        # action="store_true",
                        help="whether freeze the embedding layer, mainly for LLM embedding")
    parser.add_argument("--local_emb",
                        default=True,
                        type=bool,

                        # action="store_true",
                        help="whether use the LLM embedding to initilize the local embedding")
    parser.add_argument("--global_emb",
                        default=True,
                        type=bool,

                        # action="store_true",
                        help="whether use the LLM embedding to substitute global embedding")
    parser.add_argument("--thresholdA",
                        default=0.5,
                        type=float,
                        help="mask rate for AMID")
    parser.add_argument("--thresholdB",
                        default=0.5,
                        type=float,
                        help="mask rate for AMID")
    parser.add_argument("--hidden_size_attr",
                        default=32,
                        type=int,
                        help="the hidden size of attribute embedding")
    parser.add_argument("--max_len",
                        default=200,
                        type=int,
                        help="the max length of input sequence")
    # contrastive & adversarial
    #根据论文中电影域参数选取
    parser.add_argument("--alpha",
                        default=0.1,
                        type=float,
                        help="the weight of auxiliary loss")
    parser.add_argument("--beta",
                        default=0.1,
                        type=float,
                        help="the weight of regulation loss")
    parser.add_argument("--tau_reg",
                        default=1,
                        type=float,
                        help="the temperature for contrastive loss")
    parser.add_argument("--tau",
                        default=1,
                        type=float,
                        help="the temperature for contrastive loss")
    # training
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--epoch", type=int, default=100)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--lambda_src", type=float, default=1.0)


    args = parser.parse_args()
    return args