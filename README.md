# Language Modeling from Scratch (Standford University, Spring 2026)

This repository builds and assembles all sub components of language transformer following the course structure provided by Standford University in Spring 2026 instructed by Percy Liang, Tatsunori Hashimoto Herman Brunborg, Steven Cao, and Marcel Rod.

Following the  1\textsuperscript{st} assignment, I have implemented and successfully tested the following sub-components of language transformer from scratch:
- Byte-Pair Encoding (BPE) tokenizer withs support for special tokens
- RMS Normalization
- Linear Layer
- Softmax function
- Scaled dot product attention
-  Rotary Position Embedding (ROPE)
- Causaul Mutli-head Attention Mechanism
- Swiglu activation function / Pointwise feedforward Network
- Assembled full transformer Language Model

### Resource Account for GPT Variants


| Model Variant | Forward FLOPs | Trainable Parameters | Total Memory (Bytes) |
| :--- | :---: | :---: | :---: |
| **GPT-2 Small** | `2.916483e+11` | `1.621486e+08` | `5.188755e+09` |
| **GPT-2 Large** | `1.768531e+12` | `8.335910e+08` | `2.667491e+10` |
| **GPT-2 XL** | `3.516770e+12` | `1.640453e+09` | `5.249449e+10` |

## Memory Footprint & Batch Size Analysis (GPT-2 Variants)

Estimated peak GPU memory consumption (`FP32`, AdamW optimizer) and maximum batch capacity on an **80 GB GPU**:

| Model Variant | Memory Footprint (Batch Size = 2) | Approx. Memory (GB) | Max Batch Size on 80 GB |
| :--- | :---: | :---: | :---: |
| **GPT-2 (Small)** | `8.191848e+09` bytes | ~8.19 GB | **21** |
| **GPT-2 (Large)** | `2.079626e+10` bytes | ~20.80 GB | **4** |
| **GPT-2 (XL)** | `5.558054e+10` bytes | ~55.58 GB | **2** |

### Raw Output
```text
Investigating the memory footprint for GPT Variants for 2 batch
Memory for GPT2 (Small) 8.191848e+09
Memory for GPT2 (Large) 2.079626e+10
Memory for GPT2 (XL) 5.558054e+10

Investigating Batch size required to train GPT variants on 80GB
Max Batches for GPT2 (Small) on 80GB = 21 batches
Max Batches for GPT2 (Large) on 80GB = 4 batches
Max Batches for GPT2 (XL) on 80GB = 2 batches
```
