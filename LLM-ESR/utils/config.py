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

    parser.add_argument("--dataset_meta_path", type=str, default="dataset_process_video_and_cd.pkl")
    parser.add_argument("--target_val_path", type=str, default="target_val_candidate_99neg_video_and_cd.pkl")
    parser.add_argument("--target_test_path", type=str, default="target_test_candidate_99neg_video_and_cd.pkl")
    parser.add_argument("--source_val_path", type=str, default="source_val_candidate_99neg_video_and_cd.pkl")


    # model
    parser.add_argument("--hidden_size", type=int, default=64)
    parser.add_argument("--dropout_rate", type=float, default=0.5)
    parser.add_argument("--num_blocks", type=int, default=2)
    parser.add_argument("--trm_num", type=int, default=2)

    # llm embedding
    parser.add_argument("--llm_path_pca_share", type=str, default="save_item_pca_filter_2_video_and_cd.pkl")
    parser.add_argument("--llm_path_pca_source_share", type=str, default="save_source_item_pca_filter_2_video_and_cd.pkl")
    
    parser.add_argument("--save_llm_origin_path", type=str, default="save_item_video_and_cd.pkl")
    parser.add_argument("--save_llm_origin_source_path", type=str, default="save_source_item_video_and_cd.pkl")
    parser.add_argument("--save_llm_path", type=str, default="/home/featurize/work/Qwen2.5/Qwen2.5-7B-Instruct")
    parser.add_argument("--llm_path_pca", type=str, default="save_item_pca_origin_video_and_cd.pkl")
    

    parser.add_argument("--item_sasrec_path", type=str, default="save_item_sasrec_2_video_and_cd.pkl")
    parser.add_argument("--source_item_sasrec_path", type=str, default="save_source_item_sasrec_filter_2_video_and_cd.pkl")

    parser.add_argument("--sim_user_num",
                    default=10,
                    type=int,
                    help="the number of similar users for enhancement")
    parser.add_argument("--num_heads",
                    default=1,
                    type=int,
                    help="the number of heads in Trm layer")
    
    # training
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--epoch", type=int, default=100)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--lambda_src", type=float, default=1.0)
    parser.add_argument("--max_seq_len",
                    default=200,
                    type=int,
                    help="the max length of input sequence")
    parser.add_argument("--max_len",
                    default=200,
                    type=int,
                    help="the max length of input sequence")
    parser.add_argument("--freeze",
                    default=True,
                       )
    parser.add_argument("--alpha",
                    default=0.1,
                    type=float,
                    help="the weight of auxiliary loss")
    parser.add_argument("--user_sim_func",
                    default="kd",
                    type=str,
                    help="the type of user similarity function to derive the loss")
    parser.add_argument("--item_reg",
                        default=False,
                      
                        help="whether regularize the item embedding by CL")
    parser.add_argument("--beta",
                        default=0.1,
                        type=float,
                        help="the weight of regulation loss")
    parser.add_argument("--aug_seq",
                    default=False,
                    action="store_true",
                    help="whether use the augmented data")
    parser.add_argument("--aug_seq_len",
                    default=0,
                    type=int,
                    help="the augmented length for each sequence")
    parser.add_argument("--use_cross_att",
                    default=True,
                   
                    help="whether add a cross-attention to interact the dual-view")
    args = parser.parse_args()
    return args