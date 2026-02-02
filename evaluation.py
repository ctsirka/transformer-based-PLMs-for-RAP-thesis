import pandas as pd
import torch
from sentence_transformers import evaluation, SentenceTransformer



df_train = pd.read_csv("appA_pairs/dataset3A.csv", usecols=['paper_id', 'paper_info', 'reviewer_info', 'author_id'])
df_test = pd.read_csv("appA_pairs/test_dataset4_exp.csv", usecols=['paper_id', 'paper_info', 'reviewer_info', 'author_id'])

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

MODEL_NAME = "outputs_labels_C/four_mpnet_tuned"
# MODEL_NAME = "sentence-transformers/all-mpnet-base-v2"
# MODEL_NAME = "sentence-transformers/all-MiniLM-L12-v2"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
model = SentenceTransformer(MODEL_NAME,device=DEVICE)

# model = SentenceTransformer("outputs/safe_batch_sbert-papers-one-5000-authors-minilm-2")

score = ir_evaluator(model)
print("Returned main score:", score)