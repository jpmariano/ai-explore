1. Import Hugging Face classes
| Class               | Purpose                               |
| ------------------- | ------------------------------------- |
| `GPT2TokenizerFast` | Converts text → token IDs             |
| `GPT2Model`         | The actual transformer neural network |


Tokenizer = text processor
Model = neural network brain

2. Load the GPT-2 tokenizer
tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
This downloads GPT-2’s BPE tokenizer files:
vocab.json
merges.txt
tokenizer config
Internally this creates:
Text
 ↓
Byte-level BPE
 ↓
Token IDs
Example:
tokens = tokenizer("Hello world!")
print(tokens)
Produces something like:
{
  'input_ids': [15496, 995, 0],
  'attention_mask': [1, 1, 1]
}

3. Load the GPT-2 transformer model
model = GPT2Model.from_pretrained("gpt2")
This downloads the actual neural network weights.

Internally:
Embedding Layer
↓
Transformer Block 1
↓
Transformer Block 2
↓
...
↓
Transformer Block 12

GPT-2 small has:
12 transformer layers
hidden size = 768
12 attention heads

This is the actual LLM.

4. Your input text
text = "Hello world!"   

5. Convert text → tensors
inputs = tokenizer(text, return_tensors="pt")

This is VERY important.
Without return_tensors:

tokenizer(text)
returns Python lists.

With:
return_tensors="pt"
it returns PyTorch tensors.
Result:
{
  'input_ids': tensor([[15496, 995, 0]]),
  'attention_mask': tensor([[1, 1, 1]])
}

input_ids
tensor([[15496, 995, 0]])

Shape:
[batch_size, sequence_length]
so:
1 sentence
3 tokens


attention_mask
tensor([[1, 1, 1]])
This tells the transformer:
1 = real token
0 = padding token
Useful when batching different sentence lengths.

6. Run the transformer
outputs = model(**inputs)
This is the forward pass through the LLM.
The **inputs expands:
model(
    input_ids=tensor([[15496, 995, 0]]),
    attention_mask=tensor([[1, 1, 1]])
)

Internally:
Token IDs
↓
Embedding lookup
↓
Positional embeddings
↓
Self-attention
↓
Feed-forward layers
↓
Transformer output

7. Inspect the output shape
print(outputs.last_hidden_state.shape)
Output:
torch.Size([1, 3, 768])
Meaning:
batch_size = 1
tokens = 3
hidden_dimension = 768

What does this actually contain?
The model now produced a contextual vector for EACH token.
Conceptually:
"Hello"  -> [0.12, -0.44, ...]
"world"  -> [0.91,  0.08, ...]
"!"      -> [-0.55, 0.77, ...]

But now these vectors are:
context-aware
attention-enhanced
transformed by 12 layers
Unlike raw embeddings.

Full Flow
"Hello world!"
        ↓
Tokenizer (BPE)
        ↓
[15496, 995, 0]
        ↓
Tensor
        ↓
Embedding Layer
        ↓
Position Embeddings
        ↓
Transformer Layers
        ↓
Contextual Hidden States

Difference Between Embeddings vs Hidden States
Earlier you created:
nn.Embedding(...)
That gives:
Static embeddings
Meaning:
"bank" always has same vector
After transformer layers:
outputs.last_hidden_state
you get:
Contextual embeddings
Meaning:
"bank" in:- river bank- bank accountgets different vectors
That contextual understanding is the core breakthrough of transformers.