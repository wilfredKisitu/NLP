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
