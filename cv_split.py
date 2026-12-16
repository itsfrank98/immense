"""Split the dataset into 10 splits for k fold cross validation"""

import pandas as pd
import os
from utils import read_edg_file, write_edg_file
from sklearn.model_selection import StratifiedShuffleSplit
from tqdm import tqdm

def extract_network_nodes(network, ids_to_extract):
    final_network = []
    for edge in tqdm(network):
        if edge[0] in ids_to_extract and edge[1] in ids_to_extract:
            final_network.append(edge)
    return final_network

src = "dataset/IMMENSE_dataset"
df = pd.read_csv(f"{src}/full_dataset.tsv", sep="\t")
social_network = read_edg_file("dataset/IMMENSE_dataset/graph/social_network.edg")
spatial_network = read_edg_file("dataset/IMMENSE_dataset/graph/spatial_network.edg")

splitter = StratifiedShuffleSplit(n_splits=9, test_size=0.2, random_state=42)

splits = [
    (df.iloc[train_idx].copy(), df.iloc[test_idx].copy())
    for train_idx, test_idx in splitter.split(df, df["label"])
]

for i, s in enumerate(splits):
    train, test = s
    print(len(train), len(test))
    os.makedirs(f"{src}/fold_{i+2}", exist_ok=True)
    os.makedirs(f"{src}/graph/fold_{i+2}", exist_ok=True)

    train.to_csv(f"{src}/fold_{i+2}/train.tsv", sep="\t", index=False)
    test.to_csv(f"{src}/fold_{i+2}/test.tsv", sep="\t", index=False)
    train_ids = set(train["id"].tolist())
    test_ids = set(test["id"].tolist())

    social_network_train = extract_network_nodes(social_network, train_ids)
    social_network_test = extract_network_nodes(social_network, test_ids)

    spatial_network_train = extract_network_nodes(spatial_network, train_ids)
    spatial_network_test = extract_network_nodes(spatial_network, test_ids)

    write_edg_file(social_network_train, f"{src}/graph/fold_{i+2}/social_network_train.edg")
    write_edg_file(social_network_test, f"{src}/graph/fold_{i+2}/social_network_test.edg")
    write_edg_file(spatial_network_train, f"{src}/graph/fold_{i+2}/spatial_network_train.edg")
    write_edg_file(spatial_network_test, f"{src}/graph/fold_{i+2}/spatial_network_test.edg")

