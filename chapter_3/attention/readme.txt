x represents:
"The" -> [1.0, 0.0, 1.0, 0.0]
"cat" -> [0.0, 2.0, 0.0, 2.0]
"sat" -> [1.0, 1.0, 1.0, 1.0]

Attention formula
Attention(Q, K, V) = softmax(QKᵀ / √dₖ) V

In code:
scores = Q @ K.T
scaled_scores = scores / (d_k ** 0.5)
attention_weights = F.softmax(scaled_scores, dim=-1)
output = attention_weights @ V

Meaning of Q, K, V

Think of them like this:
Query = what am I looking for?
Key   = what do I contain?
Value = what information do I pass along?

Why attention matters

Before attention, each token is just itself:

"cat" = cat vector

After attention, each token becomes context-aware:

"cat" = cat + information from "The" + information from "sat"

So this:

The cat sat

becomes:

"The" understands nearby words
"cat" understands it is the subject
"sat" understands what did the sitting

That is the core idea behind transformers.