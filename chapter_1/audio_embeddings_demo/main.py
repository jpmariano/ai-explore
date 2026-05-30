import torch
import torchaudio
#pip install torch torchaudio torchvision torchcodec
#brew install ffmpeg
print("---- Audio to Input Embeddings Demo ----")

audio_path = "sample.wav"

# Step 1: Load audio
waveform, sample_rate = torchaudio.load(audio_path)

print("\nStep 1: Raw audio waveform")
print("Waveform shape:", waveform.shape)
print("Sample rate:", sample_rate)

# Step 2: Convert stereo to mono if needed
waveform = waveform.mean(dim=0, keepdim=True)

print("\nStep 2: Mono waveform")
print("Waveform shape:", waveform.shape)

# Step 3: Convert waveform to Mel spectrogram
mel_transform = torchaudio.transforms.MelSpectrogram(
    sample_rate=sample_rate,
    n_fft=1024,
    hop_length=256,
    n_mels=80
)

mel_spectrogram = mel_transform(waveform)

print("\nStep 3: Mel spectrogram")
print("Mel spectrogram shape:", mel_spectrogram.shape)

# Shape: [channels, mel_bins, time_steps]
# Example: [1, 80, 500]

# Step 4: Prepare features for embedding
audio_features = mel_spectrogram.squeeze(0).T

print("\nStep 4: Audio features")
print("Audio features shape:", audio_features.shape)

# Shape: [time_steps, mel_bins]

# Step 5: Create audio embedding layer
input_dim = 80
embedding_dim = 256

audio_embedding_layer = torch.nn.Linear(input_dim, embedding_dim)

# Step 6: Convert audio features to embeddings
audio_embeddings = audio_embedding_layer(audio_features)

print("\nStep 5: Audio embeddings")
print("Audio embeddings shape:", audio_embeddings.shape)

print("\nMeaning:")
print("[time_steps, embedding_dim]")
print(audio_embeddings.shape)

print("---- End Audio Demo ----")