import pandas as pd
import torch
import random
import math
from sentence_transformers import SentenceTransformer, losses, InputExample, models, datasets
from torch.utils.data import Dataset, DataLoader
from collections import defaultdict

# MODEL_NAME = "sentence-transformers/all-MiniLM-L12-v2"
MODEL_NAME = "sentence-transformers/all-mpnet-base-v2"  
OUTPUT_DIR = "outputs_labels_C/four_mpnet_tuned"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

#hyperparameter values 
MAX_SEQ_LEN = 384               
BATCH_SIZE = 64                
EPOCHS = 1
LR = 1e-05
WARMUP_RATIO = 0.06             
SEED = 42



random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

df = pd.read_csv("appC_pairs/dataset3C.csv", usecols=['paper_id', 'paper_info', 'reviewer_info', 'author_id', 'label'])

df['label'] = df['label'].astype(float)

train_examples = []
for row in df.itertuples(index=False):
    
    train_examples.append(
        InputExample(
            texts=[row.paper_info, row.reviewer_info],
            label=float(row.label)
        )
    )

print("Num training examples:", len(train_examples))

model = SentenceTransformer(MODEL_NAME,device=DEVICE)
model.max_seq_length = MAX_SEQ_LEN
train_loss = losses.CoSENTLoss(model)

train_dataloader = DataLoader(
    train_examples,
    shuffle=True,   # normal shuffling, no need for conflict-free batching
    batch_size=BATCH_SIZE,
    collate_fn=model.smart_batching_collate
)

steps_per_epoch = len(train_dataloader)
warmup_steps = max(50, int(WARMUP_RATIO * steps_per_epoch))

print(f"Steps per epoch: {steps_per_epoch}, warmup_steps: {warmup_steps}")


model.fit(
    train_objectives=[(train_dataloader, train_loss)],
    epochs=EPOCHS,
    warmup_steps=warmup_steps,
    optimizer_params={"lr": LR},
    use_amp=torch.cuda.is_available(),
    output_path=OUTPUT_DIR,
    show_progress_bar=True,
)

model.save(OUTPUT_DIR)
print(f"Model saved to: {OUTPUT_DIR}")