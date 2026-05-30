Token embeddings alone do not know where a token appears.
The same token ID gets the same token embedding every time.

Positional embeddings add location information.
So the final input embedding depends on both:
token meaning + token position.

The key line is:

input_embeddings = token_embeddings + positional_embeddings