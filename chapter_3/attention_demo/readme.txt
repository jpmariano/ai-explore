scores = Q @ K.T
Query-Key similarity calculation
How much should each token attend to every other token?


What this teaches

Suppose you see:

Token: cat
  attends to   The: 0.10
  attends to   cat: 0.70
  attends to   sat: 0.20

This means:

When processing "cat":

70% attention goes to itself
20% attention goes to "sat"
10% attention goes to "The"

So the new "cat" representation becomes:

(cat vector × 0.70)
+
(sat vector × 0.20)
+
(The vector × 0.10)

That weighted combination becomes the new contextual representation of "cat".

Key Insight

Attention is basically:

Similarity scoring
+
Weighted information sharing

Each token asks:

Which other tokens are important to me?

Then combines information from them.

Real Transformer Version

In actual transformers:

embeddings
↓
linear layers
↓
Q, K, V
↓
attention
↓
new contextual embeddings

---------------------------------
The Evolution of Attention
1. Simplified attention
        ↓
2. Self-attention with trainable weights
        ↓
3. Causal (masked) self-attention
        ↓
4. Multi-head attention

1. Simplified Attention

This is the teaching version.
Usually:
Q = K = V = embeddings directly
No learned weights yet.
Example:
scores = x @ x.T
weights = softmax(scores)
output = weights @ x

Purpose:
Understand the core attention math
This teaches:
similarity scoring
weighted averaging
contextual token mixing

But:
No learning yet

2. Self-Attention with Trainable Weights
This is the REAL transformer attention.
Now:
Q = Wq(x)
K = Wk(x)
V = Wv(x)
using learned matrices:
Wq, Wk, Wv
This is what actual LLMs use.
Why important?
Because the model learns:
What information matters
instead of using raw embeddings directly.
This is the transformer breakthrough.

3. Causal Attention (Masked Self-Attention)
This adds:
A mask preventing future token access
Example:
"I love deep learning"
When predicting:
"deep"
the model CANNOT see:
"learning"
Otherwise it would cheat.
So attention matrix becomes:
token 1 -> can see token 1
token 2 -> can see tokens 1-2
token 3 -> can see tokens 1-3

Future positions are masked:
before softmax.
This is what GPT models use.

4. Multi-Head Attention
Instead of ONE attention operation:
single Q,K,V
we use MANY:
head 1
head 2
head 3
...

Each head learns different relationships.
Example:

Head	Might Learn
1	grammar
2	subject/object
3	long-term dependency
4	punctuation

Then all heads are combined.
This gives transformers much richer understanding.

Important Clarification

These are NOT four separate architectures.
Real GPT attention is usually:

Multi-head
+
Masked/Causal
+
Self-attention
+
Trainable QKV

ALL together.
Real GPT Attention Stack

GPT-style attention is:

Self-attention
+
trainable Q,K,V
+
causal masking
+
multi-head attention

Modern transformer attention is basically:
MultiHead(
    Masked(
        Softmax(QKᵀ / √d)
    )V
)
That is the core of GPT-style LLMs.

Transformer Family Differences
| Model    | Causal Mask? | Multi-head? |
| -------- | ------------ | ----------- |
| GPT      | Yes          | Yes         |
| BERT     | No           | Yes         |
| T5       | Decoder yes  | Yes         |
| Llama    | Yes          | Yes         |
| DeepSeek | Yes          | Yes         |

Causal masking is used to prevent the model from “seeing the future” during text generation.

