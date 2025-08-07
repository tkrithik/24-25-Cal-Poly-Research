import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

model = SentenceTransformer('all-MiniLM-L6-v2')
grouped_embeddings = pd.read_pickle("grouped_avg_embeddings.pkl")
group_matrix = np.vstack(grouped_embeddings['embedding'].values)
group_labels = list(zip(grouped_embeddings['Cat'], grouped_embeddings['Vid']))

def find_closest_group(input_text):
    vec = model.encode(input_text)
    sims = cosine_similarity([vec], group_matrix)[0]
    best_index = np.argmax(sims)
    best_cat, best_vid = group_labels[best_index]
    best_score = sims[best_index]
    
    return best_cat, best_vid, best_score

print("Enter a sentence (or type 'exit' to quit):")
while True:
    user_input = input("> ")
    if user_input.lower() == 'exit':
        break
    cat, vid, score = find_closest_group(user_input)
    print(f"Closest match -> Cat: {cat}, Vid: {vid}, Similarity: {score:.4f}")
