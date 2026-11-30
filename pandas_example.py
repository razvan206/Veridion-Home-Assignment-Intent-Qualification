import pandas as pd

df = pd.read_json("data/companies.jsonl", lines=True);
print(df["website"].to_string());
print(df.columns.tolist())
print(df.isna().sum())
print(df[df["website"] == "nace.dk"])