# Install Tensorflow
```bash
pip install transformers tensorflow
```

# Loading the model using transformer AutoModel
```python
from transformers import AutoModel
name_model = AutoModel.from_pretrained("model-name")
print(type(name_model))
```

# Loading the model's config using transformer AutoConfig
```python
from transformers import (AutoConfig)
bert_config = AutoConfig.from_pretrained("bert-base-cased")
print(type(bert_config))
#<class 'transformers.models.bert.configuration_bert.BertConfig'> 
```

# Load Config Directly
```python
from transformers import (BertConfig)
bert_config = AutoConfig.from_pretrained("bert-base-cased")
print(bert_config)
'''
BertConfig {
  "add_cross_attention": false,
  "architectures": [
    "BertForMaskedLM"
  ],
  "attention_probs_dropout_prob": 0.1,
  "bos_token_id": null,
  "classifier_dropout": null,
  "eos_token_id": null,
  "gradient_checkpointing": false,
  "hidden_act": "gelu",
  "hidden_dropout_prob": 0.1,
  "hidden_size": 768,
  "initializer_range": 0.02,
  "intermediate_size": 3072,
  "is_decoder": false,
  "layer_norm_eps": 1e-12,
  "max_position_embeddings": 512,
  "model_type": "bert",
  "num_attention_heads": 12,
  "num_hidden_layers": 12,
  "pad_token_id": 0,
  "position_embedding_type": "absolute",
  "tie_word_embeddings": true,
  "transformers_version": "5.8.0",
  "type_vocab_size": 2,
  "use_cache": true,
  "vocab_size": 28996
}
'''
```

# Modifying the model's configuration
```python
from transformers import (BertConfig, BertModel)
bert_config = BertConfig.from_pretrained("bert-base-cased", num_hidden_layers=10)
bert_model = BertModel("bert_config")
```

# Saving custom model
```python
from transformers import (BertConfig, BertModel)
bert_config = BertConfig.from_pretrained("bert-base-cased", num_hidden_layers=10)
bert_model = BertModel("bert_config")
bert_model.save_pretrained("my-custom-bert")
```

# Reloading custom model
```python
from transformers import (BertModel)
bert_model = BertModel("my-custom-bert")
```