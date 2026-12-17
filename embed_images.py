from pathlib import Path
import numpy as np
import open_clip
import torch
from PIL import Image

model, _, preprocess = open_clip.create_model_and_transforms(
    "ViT-B-32", pretrained="laion2b_s34b_b79k"
)
model.eval()

paths = sorted(Path("images").glob("*.jpg"))
vectors = []

with torch.no_grad():
    for i, path in enumerate(paths, start=1):
        image = preprocess(Image.open(path)).unsqueeze(0)  # (1, 3, 224, 224)
        v = model.encode_image(image)                      # (1, 512)
        v = v / v.norm()                                   # make its length 1
        vectors.append(v[0].numpy())
        if i % 100 == 0:
            print(f"{i}/{len(paths)} done")

vectors = np.stack(vectors)
np.savez("index.npz", vectors=vectors, paths=[str(p) for p in paths])
print("Saved index.npz", vectors.shape)