Hugging Face Hub
↓
from_pretrained()
↓
downloads files
↓
loads tokenizer + model
↓
save_pretrained()
↓
you now have local reusable files

{
  "n_layer": 12,
  "n_head": 12,
  "n_embd": 768,
  "vocab_size": 50257
}

| Config       | Meaning                      |
| ------------ | ---------------------------- |
| `n_layer`    | number of transformer blocks |
| `n_head`     | number of attention heads    |
| `n_embd`     | embedding/hidden dimension   |
| `vocab_size` | tokenizer vocabulary size    |
