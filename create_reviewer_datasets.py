import pandas as pd
import ast
import re
import unicodedata
import string
import time
import csv
import gc, threading
from pathlib import Path
from langdetect import detect
from langdetect.lang_detect_exception import LangDetectException
from collections import defaultdict, Counter
from ftfy import fix_text



keywords_to_delete = {'null', 'first page', 'guest editorial', 'guest editor',
                    'guest editors', 'guest speaker', '.'}

names_to_del = {'Dr.', 'JR', 'Jr.', 'Sr.', 'Ph.D.', 'PhD', 'phd', 'I','IV', 'III', 'Iii', 'II', 'IX'}


def is_english(text):
    try:
        return detect(text) == 'en'
    except LangDetectException:
        return False

def clean_keywords(keywords_list):
    try:
        keywords = ast.literal_eval(keywords_list)
        if not isinstance(keywords, list):
            return []
    except Exception:
        return []

    cleaned_keywords = []
    for kw in keywords:
        if isinstance(kw, str):
            kw_cleaned = kw.strip().lower()
            #delete useless keywords
            if(kw_cleaned not in keywords_to_delete and 'preface' not in kw_cleaned):
                cleaned_keywords.append(kw)    
    return cleaned_keywords

def clean_authors(authors_list):
    try:
        authors = ast.literal_eval(authors_list)
        if not isinstance(authors, list):
            return []
    except Exception:
        return []

    cleaned_authors = []
    for author in authors:
        #only keep authors' names and ids
        if(isinstance(author, dict) and '_id' in author and author['_id'].strip() and 'name' in author and author['name'].strip()):
            cleaned_authors.append({'_id': author['_id'], 'name': author['name']})
    return cleaned_authors

def clean_references(refs_list):
    try:
        refs = ast.literal_eval(refs_list)
        if not isinstance(refs, list):
            return []
            
    except Exception:
        return []

    out = []
    for r in refs:
        if r is None:
            continue
        rs = str(r).strip()
        if rs:
            out.append(rs)
    return out

       



def process_chunk(chunk):    

    df_filtered = chunk[
        (chunk['year'] > 2010) &
        (chunk['lang'] == 'en') &
        (chunk['keywords'].isnull() == False) & 
        (chunk['keywords'] != '[]') &
        (chunk['authors'].isnull() == False) &
        (chunk['authors'] != '[]')
    ]

    #keep entries with at least 1 valid keyword and 1 valid author
    df_filtered = df_filtered.copy()
    df_filtered ['authors'] = df_filtered['authors'].apply(clean_authors)
    df_filtered['keywords'] = df_filtered['keywords'].apply(clean_keywords)
    df_filtered['references'] = df_filtered['references'].apply(clean_references)

    df_cleaned = df_filtered[
        (df_filtered['keywords'].apply(len) > 0) & 
        (df_filtered['authors'].apply(len) > 0)
    ]

    return(df_cleaned)



def first_nonempty(series):
    for s in series:
        if isinstance(s, str) and s.strip():
            return s.strip()
    return None

def create_researchers_profiles(df_processed):
    df_exploded = df_processed.explode('authors').reset_index(drop=True)
    df_exploded['_id'] = df_exploded['authors'].apply(lambda x: x.get('_id') if isinstance(x, dict) else None)
    df_exploded['name'] = df_exploded['authors'].apply(lambda x: x.get('name') if isinstance(x, dict) else None)
   
    df_researchers = df_exploded[['_id', 'name', 'keywords', 'references']].copy()
   
    df_researchers = df_researchers.groupby('_id', as_index=False).agg(
        name=('name',first_nonempty), 
        keywords =('keywords', lambda lists: list(set(kw for sublist in lists for kw in sublist))),
        references=('references', lambda lists: [x for sub in lists for x in (sub if isinstance(sub, list) else [])])
    )
    df_researchers = df_researchers[df_researchers['name'].notna() & (df_researchers['name'].str.strip()!='')]
    return(df_researchers)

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



def create_alphabetical_dictionaries(df_researchers, letter_dict):
    for _, row in df_researchers.iterrows():
        rid = row['_id']
        name = row['name']
        keywords = set(row['keywords'])
        refs = row.get('references', []) or []

        letter = get_lastname_letter(name)

        if rid not in letter_dict[letter]:
            letter_dict[letter][rid] = {
                'name': name,
                'keywords': set(),
                'ref_counts': Counter()
            }            
        letter_dict[letter][rid]['keywords'].update(keywords)
        letter_dict[letter][rid]['ref_counts'].update(refs)
            
        
def save_alphabetical_csvs(letter_dict):
    reviewers_dir = Path(__file__).parent / "reviewers"
    reviewers_dir.mkdir(parents=True, exist_ok=True) 

    for letter, researchers in letter_dict.items():
        rows = []
        for rid, data in researchers.items():
            #keep references with count >=5
            refs_get2 = [(ref,count) for ref, count in data['ref_counts'].items() if count > 4]
            rows.append({
                '_id': rid,
                'name': data['name'],
                'interests': list(data['keywords']),
                'references': refs_get2
            })
        df_letter = pd.DataFrame(rows)
        df_letter.to_csv(reviewers_dir/f"{letter}_researchers.csv", 
                        index=False,
                        encoding="utf-8",       
                        quoting=csv.QUOTE_ALL,  
                        lineterminator="\n")


csv_file_path = 'dblpv13_wo_numberint.csv'
use_columns = ['_id', 'authors', 'keywords', 'lang', 'year', 'references']

chunk_size = 100_000
dtypes = {
    '_id': str,
    'authors': str,
    'lang': str,
    'keywords': str
}

researchers_alphabetical = defaultdict(dict)

start = time.time()

for i, chunk in enumerate(pd.read_csv(csv_file_path, usecols=use_columns, chunksize=chunk_size, dtype=dtypes, encoding='utf-8')):
    df_processed = process_chunk(chunk)
    df_researchers = create_researchers_profiles(df_processed)
    create_alphabetical_dictionaries(df_researchers, researchers_alphabetical)
    print(f"Chunk {i+1} done")    

print("Merging chunks into alphabetical csv files...")
save_alphabetical_csvs(researchers_alphabetical)
end = time.time()
print(f"Total time: {(end -start)/60:.2f} minutes")

    