1. Self-Attention

This is the revolutionary idea in transformers.

Each token looks at:

itself
every other token

to decide:

"What words are important to me?"

Example:

"The cat sat on the mat"

The word:

"sat"

may strongly attend to:

"cat"
"on"

because they are contextually related.

2. Query, Key, Value

The transformer creates:

Name	Purpose
Query	What am I looking for?
Key	What information do I contain?
Value	What information should I provide?

This happens here:
queries = W_query(input_embeddings)
keys = W_key(input_embeddings)
values = W_value(input_embeddings)

3. Attention Scores
attention_scores = queries @ keys.T
This computes similarity between tokens.

Conceptually:

How related is token A to token B?

Result:

[sequence_length, sequence_length]

Example:

[6,6]

for 6 tokens.

4. Attention Weights
Softmax converts scores into probabilities:

attention_weights = torch.softmax(...)

Now each row sums to 1.

Example:

Token "sat":
[
  0.05,
  0.60,
  0.10,
  0.20,
  0.05
]

Meaning:

mostly paying attention to "cat"

5. Context Vectors
context_vectors = attention_weights @ values

This creates a new representation for each token:

enriched with surrounding context

This is where tokens begin to "understand" surrounding words.

6. Feed-Forward Network

After attention:

each token independently passes through a neural network

Linear
↓
ReLU
↓
Linear

This lets the model:

transform information
detect patterns
build higher-level concepts

Final Big Picture
Input Embeddings
        ↓
Self-Attention
        ↓
Context-Aware Representations
        ↓
Feed Forward Network
        ↓
Transformer Output

This repeats:

12 times in GPT-2 Small
96+ times in large modern LLMs

Each layer builds deeper understanding:

grammar
syntax
semantics
reasoning
world knowledge
long-range dependencies

from nothing but next-token prediction.