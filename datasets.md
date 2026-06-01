# Using Datasets from Huggingface

```bash
pip install datasets
```
Example: https://huggingface.co/datasets/jmarianodc/healthyfoods
```python
from datasets import load_dataset
raw_datasets = load_dataset("jmarianodc/healthyfoods")
```

# Documentation
Loading and Using
https://huggingface.co/docs/datasets/loading

Good for Transforming Datasets
https://huggingface.co/docs/datasets/process

Dataset streaming lets you work with a dataset without downloading it.
http://huggingface.co/docs/datasets/stream

PyTorch  is designed to accelerate the process of building, training, and deploying deep neural networks. Built by Meta AI Research (FAIR)
https://huggingface.co/docs/datasets/use_with_pytorch

Tensorflow  is designed to accelerate the process of building, training, and deploying deep neural networks. Built by Google Brain Team
https://huggingface.co/docs/datasets/use_with_tensorflow

NumPy (short for Numerical Python) is the foundational open-source Python library used for scientific computing, data science, and machine learning.
https://huggingface.co/docs/datasets/use_with_numpy

JAX is like an enhance version of NumPy and Develop by Google Research
https://huggingface.co/docs/datasets/use_with_jax

Pandas is a fast, powerful, and flexible open-source Python library used primarily for data manipulation, analysis, and cleaning. ETL - 1GB-2GB max
https://huggingface.co/docs/datasets/use_with_pandas

Polars similar to Pandas but can handle fast ETL Pipelines 1 GB to 100+ GB
Data analysis, manipulation, and high-speed DataFrame queries. Best for Analytics
https://huggingface.co/docs/datasets/use_with_polars

PyArrow closely related to Polars
Data transport, storage formats, ecosystem plumbing. 
https://huggingface.co/docs/datasets/use_with_pyarrow

Spark similar to Polars and Arrow. It is built for distributed systems. Can handle PetaBytes of Data.
https://huggingface.co/docs/datasets/use_with_spark

Handling Huggingface Datasets Cache
https://huggingface.co/docs/datasets/cache

Cloud Storage
https://huggingface.co/docs/datasets/filesystems

Creating Search Index
https://huggingface.co/docs/datasets/faiss_es

Datasets CLI
https://huggingface.co/docs/datasets/cli

Read More on Datasets: It will show you how to create datasets
https://huggingface.co/docs/datasets 
