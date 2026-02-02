import pandas as pd
import torch
import random
import math
import numpy as np
from sentence_transformers import SentenceTransformer, losses, InputExample, models, datasets, evaluation
from torch.utils.data import DataLoader
from collections import defaultdict
import os, json
from datetime import datetime


BATCH_GRID = [64,96]
WARMUP_RATIO = 0.06
SEED = 42

EPOCHS_GRID = [1]
LR_GRID = [1e-5, 2e-5, 3e-5]
MAX_SEQ_LEN_GRID = [384]




MODEL_NAME = "sentence-transformers/all-mpnet-base-v2" 
# MODEL_NAME = "sentence-transformers/all-MiniLM-L12-v2"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


LOG_DIR  = "tuning_outputs/mpnet-one-appC"   
os.makedirs(LOG_DIR, exist_ok=True)
LOG_PATH = os.path.join(LOG_DIR, "tuning_log_mpnet_one_appC.txt")


def train(epochs, lr, max_len, batch, train_examples, output_dir, seed):
    EPOCHS = epochs
    LR = lr
    MAX_SEQ_LEN = max_len
    BATCH_SIZE = batch
    OUTPUT_DIR = output_dir

    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)    

    model = SentenceTransformer(MODEL_NAME,device=DEVICE)
    model.max_seq_length = max_len
    train_loss = losses.CosineSimilarityLoss(model)

    print("DEVICE:", DEVICE)
    print("CUDA available:", torch.cuda.is_available())
    print("Model device:", next(model.parameters()).device)


    train_dataloader = DataLoader(
        train_examples,
        shuffle=True,  # normal shuffling, no need for conflict-free batching
        batch_size=BATCH_SIZE,
        collate_fn=model.smart_batching_collate
    )           

    
    steps_per_epoch = len(train_dataloader) 
    total_steps = steps_per_epoch * EPOCHS              
    warmup_steps    = max(50, int(WARMUP_RATIO * total_steps))
                   
    model.fit(
        train_objectives=[(train_dataloader, train_loss)],  
        epochs=EPOCHS,
        optimizer_params={"lr": LR},
        warmup_steps=warmup_steps,
        use_amp=True,
        output_path=OUTPUT_DIR,
        show_progress_bar=True
    )

    model.save(OUTPUT_DIR)
    print(f"Model saved to: {OUTPUT_DIR}")
    return(OUTPUT_DIR)

def eval_model(model_path, df_train, df_test, primary_metric="mrr@10"):
    reviewers = pd.concat([df_train[['reviewer_info', 'author_id']],
                    df_test[['reviewer_info', 'author_id']]],
                    axis=0, ignore_index=True
                    ).drop_duplicates(subset=['author_id'])


    corpus = dict(zip(reviewers["author_id"].astype(str),
                    reviewers["reviewer_info"]))

    queries = (
        df_test.groupby("paper_id")["paper_info"].first()
        .astype(str)
        .to_dict()
    )

    relevant_docs = {}
    for pid, grp in df_test.groupby("paper_id"):
        reviewer_ids = grp["author_id"].astype(str).tolist()
        relevant_docs[str(pid)] = set(reviewer_ids)

    ir_evaluator = evaluation.InformationRetrievalEvaluator(
        queries=queries,
        corpus=corpus,
        relevant_docs=relevant_docs,
        name="papers_to_reviewers"
        
    )
    
    model = SentenceTransformer(model_path, device=DEVICE)

    score = ir_evaluator(model)
    metric_key = f"papers_to_reviewers_cosine_{primary_metric}"
    if metric_key not in score:
        raise KeyError(f"Metric {metric_key} not in evaluator output keys: {list(score.keys())}")

    return float(score[metric_key]), score




#train-eval split
df = pd.read_csv("appC_pairs/dataset1C.csv", usecols=['paper_id', 'paper_info', 'reviewer_info', 'author_id', 'label', 'source'])
df['label'] = df['label'].astype(float)
unique_pids = set(df['paper_id'].unique())
train_pids = set(pd.Series(list(unique_pids)).sample(frac=0.7, random_state=SEED))
eval_pids = unique_pids - train_pids

df_train = df[df['paper_id'].isin(train_pids)]
# df_val = df[df['paper_id'].isin(eval_pids) ]
df_val = df[(df['paper_id'].isin(eval_pids)) & (df['source'] == 'author')]

print(f"Train: {len(df_train)} examples | Eval: {len(df_val)} examples")
print(f"Unique train papers: {len(train_pids)} | unique eval papers: {len(eval_pids)}")

train_examples = []
for row in df_train.itertuples(index=False):
    
    train_examples.append(
        InputExample(
            texts=[row.paper_info, row.reviewer_info],
            label=float(row.label)
        )
    )

print("Num training examples:", len(train_examples))



best = None

with open(LOG_PATH, "a", encoding="utf-8") as f:
    f.write(f"\n=== TUNING START {datetime.now().isoformat(timespec='seconds')} ===\n")

for batch in BATCH_GRID:
    for epochs in EPOCHS_GRID:
        for max_len in MAX_SEQ_LEN_GRID:
            for lr in LR_GRID:
                model_dir = os.path.join(LOG_DIR, f"ep:{epochs}_len:{max_len}_lr:{lr}_batch:{batch}")
                os.makedirs(model_dir, exist_ok=True)

                path = train(epochs, lr, max_len, batch, train_examples, model_dir, SEED)
                metric, score = eval_model(path, df_train, df_val, primary_metric="mrr@10")

                line = f"Epochs: {epochs}, Max_seq_len: {max_len}, LR: {lr}, Batch: {batch}, mrr@10={metric:.4f}"
                print(line)
                with open(LOG_PATH, "a", encoding="utf-8") as f:
                    f.write(line + "\n")
                    
                if best is None or metric > best[0]:
                    best = (metric, epochs, max_len, lr, batch, path, score)

final_line = f"Best trial: mrr@10={best[0]:.4f} epochs={best[1]} max_len={best[2]} lr={best[3]} batch={best[4]} model_dir={best[5]}"
print("\n" + final_line)
with open(LOG_PATH, "a", encoding="utf-8") as f:
    f.write(final_line + "\n")





