import pandas as pd
import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from pathlib import Path


pdir = Path(__file__).parent / "appB_pairs"
df_papers = pd.read_csv(pdir/"dataset3.csv")

def cosine(pid,rid):
    return float(paper_emb[pid_to_index[pid]] @ reviewer_emb[rid_to_index[rid]])

def label_func(row):
    pid=row["paper_id"]
    rid=row["author_id"]
    if row["count"] == 0:
        return 1.0 #true author
    else:
        return cosine(pid,rid) #frequent citer



author_info = (
    df_papers
    .groupby("author_id")["reviewer_info"]
    .first() # keep research interests once per author_id
)

paper_info = (
    df_papers
    .groupby("paper_id")["paper_info"]
    .first()              
)

fos_to_authors = (
    df_papers.groupby("first_fos")["author_id"]
    .apply(lambda s: set(s.unique()))
    .to_dict()
)

MODEL_NAME = "sentence-transformers/all-MiniLM-L12-v2"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
model = SentenceTransformer(MODEL_NAME, device=DEVICE)

all_authors = author_info.index.to_numpy()
reviewer_ids = all_authors
reviewer_texts = author_info.loc[reviewer_ids].tolist()
reviewer_emb = model.encode(
    reviewer_texts,
    batch_size=256,
    convert_to_numpy=True,
    normalize_embeddings=True,
    show_progress_bar=True
)

rid_to_index = {rid: i for i, rid in enumerate(reviewer_ids)}

# Encode all paper texts once
paper_ids = paper_info.index.to_numpy()
paper_texts = paper_info.loc[paper_ids].tolist()
paper_emb = model.encode(
    paper_texts,
    batch_size=256,
    convert_to_numpy=True,
    normalize_embeddings=True,
    show_progress_bar=True
)

pid_to_index = {pid: i for i, pid in enumerate(paper_ids)}

df_papers['label'] = df_papers.apply(label_func, axis=1)


N_NEG = 30

neg_rows = []
rng = np.random.default_rng(42)
for paper_id, group in df_papers.groupby('paper_id'):
    paper_info = group.iloc[0]["paper_info"]
    fos = group.iloc[0]["first_fos"]

    pos_authors = set(group["author_id"].unique())
    fos_authors = fos_to_authors[fos]
    
    # conflict_authors = pos_authors
    conflict_authors = pos_authors | fos_authors
    candidate_authors = np.setdiff1d(all_authors, list(conflict_authors))
    
    if len(candidate_authors) == 0:
        continue
    
    
    n_neg = min(N_NEG, len(candidate_authors))
    
    sampled_negs = np.random.choice(candidate_authors, size=n_neg, replace=False)
    

    # create negative rows
    for neg_author in sampled_negs:
        neg_rows.append({
            "paper_id": paper_id,
            "paper_info": paper_info,
            "author_id": neg_author,
            "reviewer_info": author_info.loc[neg_author],
            "count": -1,  
            "label": 0    # negative label
        })


df_negs = pd.DataFrame(neg_rows)

Cdir = Path(__file__).parent / "appC_pairs"
df_with_negs = pd.concat([df_papers, df_negs], ignore_index=True)
df_with_negs.to_csv(Cdir/"dataset3C.csv", index=False)

