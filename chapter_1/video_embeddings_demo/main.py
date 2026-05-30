import cv2
import torch
from PIL import Image
import torchvision.transforms as transforms

print("---- Full Video Transformer Pipeline ----")

torch.manual_seed(123)

# --------------------------------------------------
# Step 1: Load MP4 video
# --------------------------------------------------

print("\nStep 1: Load MP4 video")

video_path = "video.mp4"

cap = cv2.VideoCapture(video_path)

frames = []

num_frames_to_extract = 4

frame_count = 0

while True:
    ret, frame = cap.read()

    if not ret:
        break

    # Convert BGR -> RGB
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    frames.append(frame)

    frame_count += 1

    if frame_count >= num_frames_to_extract:
        break

cap.release()

print("Number of extracted frames:", len(frames))

# --------------------------------------------------
# Step 2: Convert frames to tensors
# --------------------------------------------------

print("\nStep 2: Convert frames to tensors")

image_size = 224

transform = transforms.Compose([
    transforms.Resize((image_size, image_size)),
    transforms.ToTensor()
])

frame_tensors = []

for frame in frames:
    pil_image = Image.fromarray(frame)

    frame_tensor = transform(pil_image)

    frame_tensors.append(frame_tensor)

video_tensor = torch.stack(frame_tensors)

print("Video tensor shape:")
print(video_tensor.shape)

# Shape:
# [num_frames, channels, height, width]

# Example:
# [4, 3, 224, 224]

# --------------------------------------------------
# Step 3: Add batch dimension
# --------------------------------------------------

print("\nStep 3: Add batch dimension")

video_tensor = video_tensor.unsqueeze(0)

print("Batched video tensor shape:")
print(video_tensor.shape)

# Shape:
# [batch_size, num_frames, channels, height, width]

# --------------------------------------------------
# Step 4: Split frames into patches
# --------------------------------------------------

print("\nStep 4: Split frames into patches")

batch_size, num_frames, channels, height, width = video_tensor.shape

patch_size = 16

patcher = torch.nn.Unfold(
    kernel_size=patch_size,
    stride=patch_size
)

all_frame_patches = []

for frame_index in range(num_frames):

    frame = video_tensor[:, frame_index]

    patches = patcher(frame)

    # Shape before transpose:
    # [batch_size, patch_vector_size, patches_per_frame]

    patches = patches.transpose(1, 2)

    # Shape after transpose:
    # [batch_size, patches_per_frame, patch_vector_size]

    all_frame_patches.append(patches)

video_patches = torch.stack(all_frame_patches, dim=1)

print("Video patches shape:")
print(video_patches.shape)

# Shape:
# [batch_size, num_frames, patches_per_frame, patch_vector_size]

patches_per_frame = video_patches.shape[2]

patch_vector_size = video_patches.shape[3]

print("Patches per frame:", patches_per_frame)

print("Patch vector size:", patch_vector_size)

# --------------------------------------------------
# Step 5: Convert patches into embeddings
# --------------------------------------------------

print("\nStep 5: Convert patches into embeddings")

embedding_dim = 256

patch_embedding_layer = torch.nn.Linear(
    patch_vector_size,
    embedding_dim
)

patch_embeddings = patch_embedding_layer(video_patches)

print("Patch embeddings shape:")
print(patch_embeddings.shape)

# Shape:
# [batch_size, num_frames, patches_per_frame, embedding_dim]

# --------------------------------------------------
# Step 6: Flatten into video token sequence
# --------------------------------------------------

print("\nStep 6: Flatten into video token sequence")

video_token_embeddings = patch_embeddings.reshape(
    batch_size,
    num_frames * patches_per_frame,
    embedding_dim
)

print("Video token embeddings shape:")
print(video_token_embeddings.shape)

# Shape:
# [batch_size, total_video_tokens, embedding_dim]

# --------------------------------------------------
# Step 7: Add CLS token
# --------------------------------------------------

print("\nStep 7: Add CLS token")

cls_token = torch.nn.Parameter(
    torch.randn(1, 1, embedding_dim)
)

cls_tokens = cls_token.expand(batch_size, -1, -1)

video_token_embeddings = torch.cat(
    [cls_tokens, video_token_embeddings],
    dim=1
)

print("Video token embeddings with CLS shape:")
print(video_token_embeddings.shape)

# --------------------------------------------------
# Step 8: Add positional embeddings
# --------------------------------------------------

print("\nStep 8: Add positional embeddings")

sequence_length = video_token_embeddings.shape[1]

position_embedding_layer = torch.nn.Embedding(
    sequence_length,
    embedding_dim
)

position_ids = torch.arange(sequence_length)

positional_embeddings = position_embedding_layer(position_ids)

input_embeddings = (
    video_token_embeddings + positional_embeddings
)

print("Positional embeddings shape:")
print(positional_embeddings.shape)

print("Final input embeddings shape:")
print(input_embeddings.shape)

# --------------------------------------------------
# Step 9: Transformer encoder
# --------------------------------------------------

print("\nStep 9: Transformer encoder")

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

transformer_output = transformer_encoder(
    input_embeddings
)

print("Transformer output shape:")
print(transformer_output.shape)

# --------------------------------------------------
# Step 10: CLS token output
# --------------------------------------------------

print("\nStep 10: CLS token output")

cls_output = transformer_output[:, 0]

print("CLS output shape:")
print(cls_output.shape)

# --------------------------------------------------
# Step 11: Classification head
# --------------------------------------------------

print("\nStep 11: Classification head")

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

print("Predicted class:")
print(predicted_class.item())

# --------------------------------------------------
# Summary
# --------------------------------------------------

print("\n---- Summary ----")

print("Video tensor:", video_tensor.shape)

print("Video patches:", video_patches.shape)

print("Patch embeddings:", patch_embeddings.shape)

print("Video token embeddings:",
      video_token_embeddings.shape)

print("Positional embeddings:",
      positional_embeddings.shape)

print("Input embeddings:",
      input_embeddings.shape)

print("Transformer output:",
      transformer_output.shape)

print("CLS output:",
      cls_output.shape)

print("Logits:",
      logits.shape)

print("\n---- End Video Transformer Demo ----")