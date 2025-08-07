import pandas as pd
import torch
from transformers import BertTokenizer, BertModel
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import re

def parse_structs(filepath):
    with open(filepath, 'r') as file:
        content = file.read()
    structs = {}
    struct_entries = re.findall(r"Struct (\d+):\s+a: \[([\d,\s]+)\]", content)
    for struct_id, indices in struct_entries:
        index_list = list(map(int, indices.split(',')))
        structs[int(struct_id)] = index_list
    return structs

def get_bert_embedding(text, tokenizer, model):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
    with torch.no_grad():
        outputs = model(**inputs)
    return outputs.last_hidden_state[:, 0, :].squeeze().numpy()

def main():
    # Load data
    df = pd.read_csv("tt.csv")

    # Parse struct indices
    structs = parse_structs("gold_structs_output.txt")

    # Load BERT model and tokenizer
    tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
    model = BertModel.from_pretrained("bert-base-uncased")
    model.eval()

    results = {}
    for struct_id, indices in structs.items():
        valid_indices = [i for i in indices if i < len(df)]
        if not valid_indices:
            continue  # skip structs with no valid indices
        texts = df["Text"].iloc[valid_indices].astype(str).tolist()

        embeddings = [get_bert_embedding(text, tokenizer, model) for text in texts]
        sims = [cosine_similarity([embeddings[i]], [embeddings[j]])[0][0]
                for i in range(len(embeddings)) for j in range(i + 1, len(embeddings))]
        avg_score = np.mean(sims) if sims else 0
        results[struct_id] = avg_score

    result_df = pd.DataFrame.from_dict(results, orient='index', columns=['Average Cosine Similarity'])
    result_df.index.name = 'Struct ID'
    result_df.to_csv("bert_similarity_scores.csv")
    print(result_df)

if __name__ == "__main__":
    main()