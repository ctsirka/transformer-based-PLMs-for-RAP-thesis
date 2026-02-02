import pandas as pd
import ast
import re
import string
import unicodedata
from pathlib import Path

names_to_del = {'Dr.', 'JR', 'Jr.', 'Sr.', 'Ph.D.', 'PhD', 'phd', 'I','IV', 'III', 'Iii', 'II', 'IX'}

def get_lastname_letter(name):
    name = name.strip()

    if ',' in name: 
        split_name = name.split(',')
        if not split_name:
            return "other"
        if split_name[-1].strip() in names_to_del: # e.g. Name Lastname, Jr.
            actual_name = split_name[0].split()
            last_name = actual_name[-1].strip()
        else: # Lastname, Name
            last_name = split_name[0].strip() 
        if not last_name:
            return "other"
        
    else: # No ',' included split on ' ' 
        split_name = name.split()
        cleaned_parts = [re.sub(r"[^a-zA-Z\s\-']", '', part) for part in split_name]
        cleaned_parts = [part for part in cleaned_parts if part]
        if not cleaned_parts:
            return "other"

        if cleaned_parts[-1].strip() in names_to_del and len(cleaned_parts) > 1: #Name Lastname III
            last_name = cleaned_parts[-2].strip()
        else:
            last_name = cleaned_parts[-1].strip() # Name Lastname
    
    first_char = last_name[0].lower()
    normalized = unicodedata.normalize('NFKD', first_char) #remove accents and marks
    ascii_char = ''.join([c for c in normalized if not unicodedata.combining(c)]).lower()

    if not ascii_char or ascii_char[0] not in string.ascii_lowercase:
        return "other"

    return ascii_char[0]

def clean_list(list_field):
    if isinstance(list_field, list):
        return ', '.join(list_field)
    try:
        items = ast.literal_eval(list_field)
        if isinstance(items, list):
            joined_items = ', '.join(items)
            return joined_items
    except (ValueError, SyntaxError):
        pass
    return list_field

MAX_PAIRS_PER_PAPER = 20
def keep_extra_pairs_per_paper(group):
    authors = group[group['source'] == 'author']
    references = group[group['source'] == 'references']

    n_authors = len(authors)
    remaining_slots = MAX_PAIRS_PER_PAPER - n_authors

    if remaining_slots <= 0:
        return authors
    if len(references) > remaining_slots:
        references = references.sample(n=remaining_slots, random_state=42)
    
    return pd.concat([authors, references], ignore_index=True)



papers_dir = Path(__file__).parent / "paper_datasets"
df_papers = pd.read_csv(papers_dir/"dataset3.csv")

# df_papers.info()
# print(df_papers.head())

#explode authors
df_papers['first_fos'] = df_papers['fos'].str.split(",").str[0].str.strip()
df_papers['authors'] = df_papers['authors'].apply(lambda x: ast.literal_eval(x))
df_papers = df_papers.explode('authors', ignore_index=True)

#seperate author details
df_papers['author_id'] = df_papers['authors'].str.get('_id')
df_papers['author_name'] = df_papers['authors'].str.get('name')

df_papers.drop(columns=['authors','year','lang'], inplace=True)
df_papers.rename(columns={'_id': 'paper_id'}, inplace=True)
df_papers['author_id'] = df_papers['author_id'].astype('string')
df_papers['letter'] = df_papers['author_name'].apply(get_lastname_letter)

paper_meta = df_papers[['paper_id', 'title', 'fos', 'abstract', 'first_fos']]
#group by letter, access each reviewer file once
for L, idx in df_papers.groupby('letter', sort=False).groups.items():
    reviewers_dir = Path(__file__).parent / "reviewers"
    df_L_reviewers = pd.read_csv(reviewers_dir/f"{L}_researchers.csv", usecols = ['_id', 'interests'])

    lookup = df_L_reviewers.set_index('_id')['interests']      
    df_papers.loc[idx, 'interests'] = df_papers.loc[idx, 'author_id'].map(lookup)

df_papers.drop(columns=['letter'], inplace=True)


df_papers['source'] = 'author'
#prepare data for training
df_papers['paper_info'] = (
    "Title: " + df_papers['title'] + ". " +
    "Fields of study: " + df_papers['fos'] + ". " +
    "Abstract: " + df_papers['abstract']
)

df_papers['interests'] = df_papers['interests'].apply(clean_list)
df_papers['reviewer_info'] = (
    "Research interests: " + df_papers['interests']
)
df_papers['count'] = 0

#check for references, for papers with < 20 positive pairs
paper_ids = set(df_papers['paper_id'].astype(str).unique())
authors_per_paper = df_papers.groupby('paper_id')['author_id'].nunique()
papers_to_check = authors_per_paper[authors_per_paper < 20].index
paper_ids = set(papers_to_check.astype(str))

rev_dir = Path(__file__).parent / "refs_5_pid_matches"
df_rev = pd.read_csv(rev_dir/"reviewer_5_pid_matches_d3.csv", dtype=str)

df_rev = df_rev.rename(columns={'_id': 'author_id', 'reference': 'paper_id'})

df_rev['paper_id'] = df_rev['paper_id'].astype(str)
df_papers['paper_id'] = df_papers['paper_id'].astype(str)

df_rev = df_rev[df_rev['paper_id'].isin(paper_ids)]
df_rev = df_rev.merge(paper_meta, on='paper_id', how='left')

df_rev['paper_info'] = (
    "Title: " + df_rev['title'] + ". " +
    "Fields of study: " + df_rev['fos'] + ". " +
    "Abstract: " + df_rev['abstract']
)

df_rev['interests'] = df_rev['interests'].apply(clean_list)
df_rev['reviewer_info'] = (
    "Research interests: " + df_rev['interests']
)
df_rev['source'] = 'references'

cols_out = ['paper_id', 'title', 'fos', 'abstract', 'author_id', 'paper_info', 'reviewer_info', 'source', 'count', 'first_fos']

author_out = df_papers[cols_out].copy()
refer_out  = df_rev[cols_out].copy()
final_pairs = pd.concat([author_out, refer_out], ignore_index=True)

before_count = len(final_pairs)

final_pairs = final_pairs.dropna(subset=['reviewer_info'])
after_count = len(final_pairs)
# Drop rows where they are empty strings or just whitespace
final_pairs = final_pairs[(final_pairs['reviewer_info'].str.strip() != '')]
final_pairs = (
    final_pairs.groupby("paper_id", group_keys=False)
    .apply(keep_extra_pairs_per_paper)
    .reset_index(drop=True)
)


dropped_count = before_count - after_count

print(f"Dropped {dropped_count} entries (from {before_count} down to {after_count}).")

pairs_dir = Path(__file__).parent / "appB_pairs"
pairs_dir.mkdir(parents=True, exist_ok=True) 

final_pairs.to_csv(appB_pairs/"dataset3B.csv", index=False)

