from pathlib import Path
from datasets import load_dataset

KEEP = {"Lips", "Nails", "Makeup", "Eyes"}

folder = Path("images")
folder.mkdir(exist_ok=True)

data = load_dataset("ceyda/fashion-products-small", split="train")
data = data.filter(lambda c: c in KEEP, input_columns="subCategory")

for row in data:
    name = f"{row['subCategory']}_{row['id']}.jpg"
    row["image"].convert("RGB").save(folder / name)

print(f"Saved {len(data)} images")
