import pandas as pd

data = pd.read_csv(
    "dataset/train_data.txt",
    sep=":::",
    engine="python",
    names=["id", "title", "genre", "description"]
)

print("Total samples:", len(data))
print("\nGenre counts:")
print(data["genre"].str.strip().value_counts().to_string())

print("\nAvg description length (words):")
data["desc_len"] = data["description"].str.split().str.len()
print(data["desc_len"].describe())