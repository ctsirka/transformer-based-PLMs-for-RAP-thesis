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


BATCH_SIZE = 256
WARMUP_RATIO = 0.06
SEED = 42

EPOCHS_GRID = [1]
LR_GRID = [1e-5, 2e-5]
MAX_SEQ_LEN_GRID = [384]




# MODEL_NAME = "sentence-transformers/all-mpnet-base-v2" 
MODEL_NAME = "sentence-transformers/all-MiniLM-L12-v2"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


LOG_DIR  = "tuning_outputs/mini_refs_full_grid"   
os.makedirs(LOG_DIR, exist_ok=True)
LOG_PATH = os.path.join(LOG_DIR, "tuning_log_mini_refs_full_grid.txt")

def prepare_safe_batches(df, batch_size, seed):
    random.seed(seed)
    paper_text = df.groupby("paper_id")["paper_info"].first().to_dict()
    pos_by_paper = defaultdict(list) #true authors for every paper
    for pid, grp in df.groupby("paper_id"):
        rids = grp["author_id"].tolist()
        random.shuffle(rids)
        pos_by_paper[pid] = rids #true authors for pid

    reviewer_text = df.groupby('author_id')['reviewer_info'].first().to_dict()

    paper_ids = list(pos_by_paper.keys())
    num_papers = len(paper_ids)
    max_pos = max(len(v) for v in pos_by_paper.values())  # #rounds to cover all positives

    print(f"#papers: {num_papers} | max positives per paper: {max_pos} | total pairs: {len(df)}")

    all_examples = []
    all_batches = []
    flat_pids =[]
    flat_rids =[]
    offset =0

    for r in range(max_pos):
        examples_r, round_pids, round_rids = [], [], []
        for pid in paper_ids:
            rids = pos_by_paper[pid]
            rid = rids[r % len(rids)]
            examples_r.append(InputExample(texts=[paper_text[pid], reviewer_text[rid]], guid=str(pid)))
            round_pids.append(pid)
            round_rids.append(rid)

        idxs = list(range(len(examples_r)))
        random.shuffle(idxs)

        batches_r = []
        remaining = idxs
        while remaining:
            used_reviewers = set()
            blocked_reviewers = set()
            batch, next_remain = [],[]
            
            for i in remaining:
                if len(batch) >= batch_size:
                    next_remain.append(i)
                    continue
                pid = round_pids[i]
                rid = round_rids[i]

                coauthors = set(pos_by_paper[pid])
                authors_in_batch = bool(used_reviewers & coauthors)
                conflict = (rid in used_reviewers) or (rid in blocked_reviewers) or authors_in_batch
                        
                
                if conflict:
                    next_remain.append(i)
                else:
                    batch.append(i)
                    used_reviewers.add(rid)
                    blocked_reviewers.update(co for co in coauthors if co !=rid)
            remaining = next_remain
            if batch: 
                batches_r.append(batch)
        
        all_examples.extend(examples_r)
        all_batches.extend([offset + i for i in b] for b in batches_r)
        flat_pids.extend(round_pids)
        flat_rids.extend(round_rids)
        offset += len(examples_r)

    num_steps = len(all_batches)
    num_examples = sum(len(b) for b in all_batches)
    mean_b = num_examples / num_steps
    print(f"Steps: {num_steps} | Total examples: {num_examples} | mean batch={mean_b:.1f}")

    return all_examples, all_batches


def train(epochs, lr, max_len, dataset, batch_sampler, output_dir, seed):
    EPOCHS = epochs
    LR = lr
    MAX_SEQ_LEN = max_len
    OUTPUT_DIR = output_dir

    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)    

    model = SentenceTransformer(MODEL_NAME,device=DEVICE)
    model.max_seq_length = max_len
    train_loss = losses.MultipleNegativesRankingLoss(model)

    print("DEVICE:", DEVICE)
    print("CUDA available:", torch.cuda.is_available())
    print("Model device:", next(model.parameters()).device)


    loader = DataLoader(
            dataset,
            batch_sampler = batch_sampler,
            collate_fn=model.smart_batching_collate,
            pin_memory=True, 
            num_workers=4
        )            

    
    steps_per_epoch = len(loader) 
    total_steps = steps_per_epoch * EPOCHS               
    warmup_steps    = max(50, int(WARMUP_RATIO * total_steps))
                   
    model.old_fit(
        train_objectives=[(loader, train_loss)],  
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
df = pd.read_csv("appB_pairs/dataset2B.csv", usecols=['paper_id', 'paper_info', 'reviewer_info', 'author_id', 'source'])
unique_pids = set(df['paper_id'].unique())
train_pids = set(pd.Series(list(unique_pids)).sample(frac=0.7, random_state=SEED))
eval_pids = unique_pids - train_pids

df_train = df[df['paper_id'].isin(train_pids)]
# df_val = df[df['paper_id'].isin(eval_pids) ]
df_val = df[(df['paper_id'].isin(eval_pids)) & (df['source'] == 'author')]

print(f"Train: {len(df_train)} examples | Eval: {len(df_val)} examples")
print(f"Unique train papers: {len(train_pids)} | unique eval papers: {len(eval_pids)}")



dataset, batch_sampler = prepare_safe_batches(df_train, BATCH_SIZE, SEED)


best = None

with open(LOG_PATH, "a", encoding="utf-8") as f:
    f.write(f"\n=== TUNING START {datetime.now().isoformat(timespec='seconds')} ===\n")


for epochs in EPOCHS_GRID:
    for max_len in MAX_SEQ_LEN_GRID:
        for lr in LR_GRID:
            model_dir = os.path.join(LOG_DIR, f"ep:{epochs}_len:{max_len}_lr:{lr}")
            os.makedirs(model_dir, exist_ok=True)

            path = train(epochs, lr, max_len, dataset, batch_sampler, model_dir, SEED)
            metric, score = eval_model(path, df_train, df_val, primary_metric="mrr@10")

            line = f"Epochs: {epochs}, Max_seq_len: {max_len}, LR: {lr}, mrr@10={metric:.4f}"
            print(line)
            with open(LOG_PATH, "a", encoding="utf-8") as f:
                f.write(line + "\n")
                
            if best is None or metric > best[0]:
                best = (metric, epochs, max_len, lr, path, score)

final_line = f"Best trial: mrr@10={best[0]:.4f} epochs={best[1]} max_len={best[2]} lr={best[3]} model_dir={best[4]}"
print("\n" + final_line)
with open(LOG_PATH, "a", encoding="utf-8") as f:
    f.write(final_line + "\n")





