'''This loads the image into memory in pixels. An image is just: rows, columns, and colors. 224 x 224 RGB image'''
image = Image.open("picture.jpg")
'''
Step 2 — Convert image to tensor. Outputs: torch.Size([3, 1280, 1280])
| Dimension | Meaning      |
| --------- | ------------ |
| 3         | RGB channels |
| 1280       | image height |
| 1280       | image width  |

What are the numbers?

Each pixel contains color intensity values.

Example:

tensor([
  [[0.2, 0.4, ...], ...],   # Red channel
  [[0.1, 0.7, ...], ...],   # Green channel
  [[0.9, 0.3, ...], ...]    # Blue channel
])

Values are normalized between:
0.0 → 1.0

Does image become tokens?

YES.
Modern Vision Transformers (ViT) convert images into:
image patches -> patch tokens -> embeddings

| Text LLM     | Vision Transformer |
| ------------ | ------------------ |
| words/tokens | image patches      |
| token IDs    | patch vectors      |
| embeddings   | patch embeddings   |


Image pipeline
Image
↓
Tensor
↓
Patches
↓
Patch embeddings
↓
CLS token
↓
Positional embeddings
↓
Transformer encoder
↓
CLS output
↓
Classification head
↓
Image prediction