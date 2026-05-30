import torch
from PIL import Image
import torchvision.transforms as transforms

print("---- Vision Transformer Pipeline Demo ----")

torch.manual_seed(123)

# --------------------------------------------------
# Step 1: Load image
# --------------------------------------------------

print("\nStep 1: Load image")

image = Image.open("picture.jpg").convert("RGB")

print("Original image size:", image.size)


# --------------------------------------------------
# Step 2: Resize and convert image to tensor
# --------------------------------------------------

print("\nStep 2: Convert image to tensor")

image_size = 224

transform = transforms.Compose([
    transforms.Resize((image_size, image_size)),
    transforms.ToTensor()
])

image_tensor = transform(image)

print("Image tensor shape:")
print(image_tensor.shape)

# Shape: [channels, height, width]
# Example: [3, 224, 224]


# --------------------------------------------------
# Step 3: Add batch dimension
# --------------------------------------------------

print("\nStep 3: Add batch dimension")

image_tensor = image_tensor.unsqueeze(0)

print("Batched image tensor shape:")
print(image_tensor.shape)

# Shape: [batch_size, channels, height, width]
# Example: [1, 3, 224, 224]


# --------------------------------------------------
# Step 4: Split image into patches
# --------------------------------------------------

print("\nStep 4: Split image into patches")

patch_size = 16

batch_size, channels, height, width = image_tensor.shape

patcher = torch.nn.Unfold(
    kernel_size=patch_size,
    stride=patch_size
)

patches = patcher(image_tensor)

print("Raw patches shape:")
print(patches.shape)

# Current shape:
# [batch_size, patch_vector_size, number_of_patches]

patches = patches.transpose(1, 2)

print("Patches shape after transpose:")
print(patches.shape)

# New shape:
# [batch_size, number_of_patches, patch_vector_size]

number_of_patches = patches.shape[1]
patch_vector_size = patches.shape[2]

print("Number of patches:", number_of_patches)
print("Patch vector size:", patch_vector_size)


# --------------------------------------------------
# Step 5: Convert patches into patch embeddings
# --------------------------------------------------

print("\nStep 5: Convert patches into patch embeddings")

embedding_dim = 256

patch_embedding_layer = torch.nn.Linear(
    patch_vector_size,
    embedding_dim
)

patch_embeddings = patch_embedding_layer(patches)

print("Patch embeddings shape:")
print(patch_embeddings.shape)

# Shape:
# [batch_size, number_of_patches, embedding_dim]


# --------------------------------------------------
# Step 6: Add CLS token
# --------------------------------------------------

print("\nStep 6: Add CLS token")

cls_token = torch.nn.Parameter(
    torch.randn(1, 1, embedding_dim)
)

cls_tokens = cls_token.expand(batch_size, -1, -1)

patch_embeddings = torch.cat(
    [cls_tokens, patch_embeddings],
    dim=1
)

print("Patch embeddings with CLS token shape:")
print(patch_embeddings.shape)

# Shape:
# [batch_size, number_of_patches + 1, embedding_dim]


# --------------------------------------------------
# Step 7: Add positional embeddings
# --------------------------------------------------

print("\nStep 7: Add positional embeddings")

sequence_length = patch_embeddings.shape[1]

position_embedding_layer = torch.nn.Embedding(
    sequence_length,
    embedding_dim
)

position_ids = torch.arange(sequence_length)

positional_embeddings = position_embedding_layer(position_ids)

print("Positional embeddings shape:")
print(positional_embeddings.shape)

input_embeddings = patch_embeddings + positional_embeddings

print("Final input embeddings shape:")
print(input_embeddings.shape)


# --------------------------------------------------
# Step 8: Transformer encoder
# --------------------------------------------------

print("\nStep 8: Pass through Transformer encoder")

encoder_layer = torch.nn.TransformerEncoderLayer(
    d_model=embedding_dim,
    nhead=8,
    dim_feedforward=embedding_dim * 4,
    batch_first=True
)

transformer_encoder = torch.nn.TransformerEncoder(
    encoder_layer,
    num_layers=2
)

transformer_output = transformer_encoder(input_embeddings)

print("Transformer output shape:")
print(transformer_output.shape)

# Shape:
# [batch_size, sequence_length, embedding_dim]


# --------------------------------------------------
# Step 9: Use CLS token for image understanding
# --------------------------------------------------

print("\nStep 9: Use CLS token output for image understanding")

cls_output = transformer_output[:, 0, :]

print("CLS output shape:")
print(cls_output.shape)

# Shape:
# [batch_size, embedding_dim]


# --------------------------------------------------
# Step 10: Classification head
# --------------------------------------------------

print("\nStep 10: Classification head")

num_classes = 10

classification_head = torch.nn.Linear(
    embedding_dim,
    num_classes
)

logits = classification_head(cls_output)

print("Logits shape:")
print(logits.shape)

print("Logits:")
print(logits)

predicted_class = torch.argmax(logits, dim=1)

print("Predicted class index:")
print(predicted_class.item())


# --------------------------------------------------
# Summary
# --------------------------------------------------

print("\n---- Summary ----")
print("Image tensor:", image_tensor.shape)
print("Patches:", patches.shape)
print("Patch embeddings:", patch_embeddings.shape)
print("Positional embeddings:", positional_embeddings.shape)
print("Input embeddings:", input_embeddings.shape)
print("Transformer output:", transformer_output.shape)
print("CLS output:", cls_output.shape)
print("Logits:", logits.shape)

print("\n---- End Vision Transformer Demo ----")