# Step 4: Embedding 与位置编码

## 目标

理解两个关键问题：
1. 离散的 token ID 怎么变成连续的向量（Token Embedding）
2. 模型怎么知道每个 token 在序列中的位置（Positional Encoding）

这两者相加，就是 Transformer 的输入。

## 核心概念

### 1. Token Embedding

`nn.Embedding` 本质上就是一个查找表：一个 `(vocab_size, embed_dim)` 的矩阵，用 token ID 作为行索引取出对应的向量。

```python
emb = nn.Embedding(vocab_size=10, embedding_dim=4)
# emb.weight.shape = (10, 4)

x = torch.tensor([2, 5, 7])       # 3 个 token ID
out = emb(x)                       # shape: (3, 4)
# out[0] == emb.weight[2]  ← 就是查表
```

这个矩阵是随机初始化的，通过训练学习到每个 token 的"语义向量"。

### 2. 为什么需要位置编码

Embedding 只看 token ID，不看位置。`[cat, sat]` 和 `[sat, cat]` 经过 Embedding 后只是行的顺序不同，模型内部的注意力机制（后续步骤）如果不加位置信息，会把它们当成一样的。

位置编码给每个位置一个独特的向量，加到 token embedding 上，让模型能区分"第 1 个位置的 cat"和"第 5 个位置的 cat"。

### 3. 两种位置编码方案

**可学习的位置编码（GPT-2 用的）：**

```python
pos_emb = nn.Embedding(max_seq_len, embed_dim)
# 每个位置一个可学习的向量，和 token embedding 一样通过训练学习
```

**正弦位置编码（原始 Transformer 论文用的）：**

```python
# 用 sin/cos 函数生成，不需要学习
# PE(pos, 2i)   = sin(pos / 10000^(2i/d))
# PE(pos, 2i+1) = cos(pos / 10000^(2i/d))
```

正弦编码的优点是能泛化到训练时没见过的长度，可学习编码的优点是更灵活。GPT-2 用的是可学习的。

### 4. 最终输入 = Token Embedding + Position Embedding

```python
token_emb = token_embedding(token_ids)   # (batch, seq_len, embed_dim)
pos_emb   = pos_embedding(positions)     # (batch, seq_len, embed_dim)
x = token_emb + pos_emb                 # 逐元素相加，shape 不变
```

两个向量直接相加。这看起来简单粗暴，但实践中效果很好。

## 代码示例

完整可运行的脚本见 `scripts/step4_embedding.py`，包含：
- Token Embedding 的查表本质验证
- 可学习位置编码
- 正弦位置编码的实现和可视化
- 两者相加构成 Transformer 输入

## 小结

- Token Embedding = 查找表，把离散 ID 映射成连续向量
- Position Embedding = 给每个位置加一个独特的向量
- GPT-2 用可学习的位置编码，最大长度 1024
- 模型的实际输入 = token_emb + pos_emb，shape 为 `(batch, seq_len, embed_dim)`

能回答以下问题就可以进入下一步：
1. `nn.Embedding(100, 64)` 的参数量是多少？
2. 如果不加位置编码，模型会丢失什么信息？
3. 可学习位置编码和正弦位置编码各有什么优缺点？
4. 为什么 token embedding 和 position embedding 可以直接相加？
