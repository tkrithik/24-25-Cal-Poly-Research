import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

model = SentenceTransformer('all-MiniLM-L6-v2')

df = pd.read_csv("tt-1.csv")
df = df[df['Txt'].apply(lambda x: isinstance(x, str))].copy()

grouped_embeddings = pd.read_pickle("grouped_avg_embeddings.pkl")
group_matrix = np.vstack(grouped_embeddings['embedding'].values)
group_labels = list(zip(grouped_embeddings['Cat'], grouped_embeddings['Vid']))

sampled_rows = df.sample(n=1000, random_state=42)

results = []
match_count = 0

for _, row in sampled_rows.iterrows():
    orig_cat, orig_vid, orig_txt = row['Cat'], row['Vid'], row['Txt']
    vec = model.encode(orig_txt)

    sims = cosine_similarity([vec], group_matrix)[0]
    best_index = np.argmax(sims)
    best_cat, best_vid = group_labels[best_index]
    best_score = sims[best_index]

    is_match = (orig_cat == best_cat) and (orig_vid == best_vid)
    if is_match:
        match_count += 1

    results.append({
        'Original Cat': orig_cat,
        'Original Vid': orig_vid,
        'Original Text': orig_txt,
        'Matched Cat': best_cat,
        'Matched Vid': best_vid,
        'Similarity Score': best_score,
        'Match': is_match
    })

results_df = pd.DataFrame(results)
match_percentage = (match_count / len(results_df)) * 100

print(f"\nExact (Cat, Vid) match percentage: {match_percentage:.2f}%")
print(results_df.head(50))
results_df.to_csv("1000_response_matches.csv", index=False)
