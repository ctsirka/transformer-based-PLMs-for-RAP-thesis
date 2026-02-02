import pandas as pd
import torch
import random
import math
from sentence_transformers import SentenceTransformer, losses, InputExample, models, datasets
from torch.utils.data import Dataset, DataLoader
from collections import defaultdict
import time


MODEL_NAME = "sentence-transformers/all-MiniLM-L12-v2"
# MODEL_NAME = "sentence-transformers/all-mpnet-base-v2"  
OUTPUT_DIR = "outputs/b256_four_minilm_refs5"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


#hyperparameter values 
MAX_SEQ_LEN = 384              
BATCH_SIZE = 256             
EPOCHS = 1
LR = 1e-05
WARMUP_RATIO = 0.06            
SEED = 42



random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)


df = pd.read_csv("appB_pairs/dataset3B.csv", usecols=['paper_id', 'paper_info', 'reviewer_info', 'author_id', 'first_fos'])
start_time = time.time()
paper_text = df.groupby("paper_id")["paper_info"].first().to_dict()
fos_dict = df.groupby("paper_id")["first_fos"].first().to_dict()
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

model = SentenceTransformer(MODEL_NAME,device=DEVICE)
model.max_seq_length = MAX_SEQ_LEN
train_loss = losses.MultipleNegativesRankingLoss(model)

print("DEVICE:", DEVICE)
print("CUDA available:", torch.cuda.is_available())
print("Model device:", next(model.parameters()).device)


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
        used_fos = set()
        used_reviewers = set()
        blocked_reviewers = set()
        batch, next_remain = [],[]
        

        for i in remaining:
            if len(batch) >= BATCH_SIZE:
                next_remain.append(i)
                continue
            pid = round_pids[i]
            rid = round_rids[i]
            fos = fos_dict[pid] 

            coauthors = set(pos_by_paper[pid])
            authors_in_batch = bool(used_reviewers & coauthors)
            fos_conflict = fos in used_fos
            conflict = (rid in used_reviewers) or (rid in blocked_reviewers) or authors_in_batch or fos_conflict
                      
            
            if conflict:
                next_remain.append(i)
            else:
                batch.append(i)
                used_reviewers.add(rid)
                blocked_reviewers.update(co for co in coauthors if co !=rid)
                used_fos.add(fos)
        remaining = next_remain
        if batch: 
            batches_r.append(batch)
    
    all_examples.extend(examples_r)
    all_batches.extend([offset + i for i in b] for b in batches_r)
    flat_pids.extend(round_pids)
    flat_rids.extend(round_rids)
    offset += len(examples_r)

dataset = all_examples
batch_sampler = all_batches
end_time = time.time()
print(f"Custom Batching Time: {end_time - start_time:.2f} seconds")
num_steps = len(all_batches)
num_examples = sum(len(b) for b in all_batches)
mean_b = num_examples / num_steps
print(f"Steps: {num_steps} | Total examples: {num_examples} | mean batch={mean_b:.1f}")

loader = DataLoader(
        dataset,
        batch_sampler = batch_sampler,
        collate_fn=model.smart_batching_collate,
        # pin_memory=torch.cuda.is_available(),
        pin_memory=True, 
        num_workers=4
    )            


steps_per_epoch = len(loader)                
warmup_steps    = max(50, int(WARMUP_RATIO * steps_per_epoch))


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

def assert_no_false_negatives(batches, pids, rids, pos_by_paper):
    for b in batches:
        batch_reviewers = set(rids[i] for i in b)
        for i in b:
            true_authors = set(pos_by_paper[pids[i]])
            others = batch_reviewers - {rids[i]}
            assert others.isdisjoint(true_authors), f"False negative in batch for paper {pids[i]}"

def assert_no_fos_conflicts(batches, pids, fos_dict):
    for b in batches:
        fos_list = [fos_dict[pids[i]] for i in b]
        if len(fos_list) != len(set(fos_list)):
            raise AssertionError("FoS conflict found in batch!")

assert_no_false_negatives(all_batches, flat_pids, flat_rids, pos_by_paper)
assert_no_fos_conflicts(all_batches, flat_pids, fos_dict)