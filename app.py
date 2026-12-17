import gradio as gr
import numpy as np
import open_clip
import torch

# Load once, when the app starts
model, _, _ = open_clip.create_model_and_transforms(
    "ViT-B-32", pretrained="laion2b_s34b_b79k"
)
model.eval()
tokenizer = open_clip.get_tokenizer("ViT-B-32")

index = np.load("index.npz")
VECTORS = index["vectors"]  # (744, 512)
PATHS = index["paths"]      # (744,)
print("Loaded", VECTORS.shape)

def search(query):
    tokens = tokenizer([query])            # (1, 77)
    with torch.no_grad():
        q = model.encode_text(tokens)      # (1, 512)
        q = q / q.norm()                   # make its length 1
    q = q[0].numpy()                       # (512,)

    scores = VECTORS @ q                   # (744,) one score per image
    best = np.argsort(-scores)[:12]        # positions of the 12 highest
    return [(str(PATHS[i]), f"{scores[i]:.3f}") for i in best]

with gr.Blocks() as demo:
    box = gr.Textbox(label="What are you looking for?")
    button = gr.Button("Search")
    gallery = gr.Gallery(label="Results", columns=4)
    button.click(search, inputs=box, outputs=gallery)

demo.launch()