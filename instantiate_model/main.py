from transformers import (AutoModel, AutoConfig, BertConfig, BertModel)
#Loading the Model using AutoModel - bert-base-cased, gpt2, or facebook/bart-base
#bert_model = AutoModel.from_pretrained("bert-base-cased")
#print(type(bert_model))

#bert_config = AutoConfig.from_pretrained("bert-base-cased")
#print(type(bert_config))
#<class 'transformers.models.bert.configuration_bert.BertConfig'> 

#bert_config = BertConfig.from_pretrained("bert-base-cased")
#print(bert_config)

bert_config = BertConfig.from_pretrained("bert-base-cased", num_hidden_layers=10)
bert_model = BertModel("bert_config")
bert_model.save_pretrained("my-custom-bert")