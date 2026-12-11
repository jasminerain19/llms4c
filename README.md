# Diagnosing Cross-Domain Gains in LLM-Enhanced Sequential Recommendation

This is the official PyTorch implementation of the paper *"Diagnosing Cross-Domain Gains in LLM-Enhanced Sequential Recommendation"*.

## Requirements

- Python >= 3.11
- PyTorch >= 2.0
- `transformers == 4.44.2`
- `accelerate`, `numpy`, `pandas`, `scikit-learn`, `scipy`, `statsmodels`, `torch_rechub`, `tqdm`

Download [`Qwen/Qwen2.5-7B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) locally and specify its path via `--save_llm_path` (or `config.py`).

## Data

We construct three domain pairs from [Amazon Review Data (2018)](https://cseweb.ucsd.edu/~jmcauley/datasets/amazon_v2/): **Movies and TV → CDs and Vinyl** (Dataset 1), **Video Games → CDs and Vinyl** (Dataset 2), and **Video Games → Electronics** (Dataset 3).

Configure the raw review and metadata paths in `config.py`, then run preprocessing once to generate the dataset snapshot and fixed 99-negative candidate files shared across all models and seeds:

```shell
python build_data_set.py --split_seed=42
```

## Offline Representation Preparation

The commands below use the default `seed=42` paths in `config.py`. For multi-seed experiments, repeat with `--seed` over `42–51` (10 seeds) or `42–46` (5 seeds) and corresponding per-seed file paths.

1. Pretrain target-domain and source-domain `SASRec` to obtain collaborative item embeddings (the target-domain run also produces the `SASRec` baseline results):
```shell
python train_SASRec.py
python train_source_SASRec.py
```

2. Extract frozen `Qwen2.5-7B-Instruct` item semantic embeddings:
```shell
python build_llm_item_emb.py --save_llm_path={llm_model_path}
```

3. Apply shared PCA (source + target) and target-only PCA for dimensionality reduction:
```shell
python train_share_PCA.py
python train_PCA.py
```

## Main Models and Diagnostic Controls

1. Train and evaluate the joint model **LLM-S4C** (10 seeds: `42–51`):
```shell
python train_user.py --lambda_src=0.5
```
Replace `train_user.py` with `train_user_shuffle.py` (**LLM-S4C-ShufUser**), `train_user_only_target.py` (**LLM-S4C-TargetOnly**), or `train_user_only_target_weight_decay.py` (**LLM-S4C-Target-WD**) for the corresponding 10-seed controls.

2. Train and evaluate the single-domain baseline **LLM-SA** (5 seeds: `42–46`):
```shell
python train_llm.py
```
Similarly, run `train_only_adapter.py --lambda_src=0.5` (**LLM-SA-Adapter**) and `train_only_user_target.py --lambda_src=0.5` (**LLM-SA-TargetOnly**) over seeds `42–46`.

## External and Training-Free Baselines

Reuse the fixed 99-negative candidate files generated in the Data step for all baselines (5 seeds: `42–46`).

### LLM-ESR (`./LLMESR`)
1. Run `build_data_set.py`, `build_llm_item_emb.py`, `get_user_embedding_new.py`, `retrieval_users_new.py`, and `PCA.py` to prepare data, LLM embeddings, and retrieved similar users.
2. Train and evaluate **LLM-ESR**:
```shell
cd ./LLMESR
python train.py --seed=42
```

### LLM4CDSR (`./LLM4CDSR`)
1. Run `build_data_set.py`, `build_llm_item_emb.py`, `PCA.py`, and `user_profile.py` to prepare data, PCA embeddings, and hierarchical LLM user profiles.
2. Train and evaluate **LLM4CDSR**:
```shell
cd ./LLM4CDSR
python train.py --seed=42
```

### Training-Free Baselines
`Pop`, `Random`, and `InvPop` are evaluated analytically on the same test queries and fixed 99-negative candidate sets under uniform random tie-breaking.

## Evaluation and Significance Testing

Each training script selects the best checkpoint by validation `Recall@10` and reports overall, item-frequency bucket (`Group 1` / `Group 2`), and source-availability (`With source` / `Without source`) `Recall@10` and `NDCG@10`, aggregated as `mean ± std` across seeds.

To compute Holm-adjusted significance tests against `LLM-SA`, export per-sample test predictions using the evaluators in `./bootstrap` and run the paired user-cluster and seed double bootstrap ($B = 10{,}000$, $\alpha = 0.05$).
