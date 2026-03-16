# Step 5: Self-Attention — 从零实现

## 目标

彻底理解 self-attention 的每一步计算，手写实现，检查每个张量的 shape，理解因果遮罩（causal mask）为什么在语言模型中必不可少，最后实现 multi-head attention。

## 核心概念

### 1. Self-Attention 在解决什么问题

Step 2 的模型每个位置只看自己的 embedding，无法利用上下文。Self-attention 让每个位置能"看到"序列中的其他位置，并决定该关注哪些。

```
"the cat sat on the ___"
                       ↑ 要预测这个词，需要看到前面的 "cat", "sat", "on" 等
```

### 2. Q, K, V 三个矩阵

对输入的每个 token 向量，分别做三次线性变换，得到 Query、Key、Value：

```python
Q = x @ W_q   # "我在找什么"
K = x @ W_k   # "我能提供什么"
V = x @ W_v   # "我的实际内容"
```

- x shape: `(batch, seq_len, embed_dim)`
- W_q, W_k, W_v shape: `(embed_dim, head_dim)`
- Q, K, V shape: `(batch, seq_len, head_dim)`

### 3. 注意力分数计算

```
Attention(Q, K, V) = softmax(Q @ K^T / √d_k) @ V
```

逐步拆解：

| 步骤 | 操作 | shape | 含义 |
|------|------|-------|------|
| 1 | `Q @ K^T` | `(batch, seq_len, seq_len)` | 每对 token 之间的相似度 |
| 2 | `/ √d_k` | 同上 | 缩放，防止 softmax 饱和 |
| 3 | mask（可选） | 同上 | 遮住未来位置 |
| 4 | `softmax` | 同上 | 归一化成概率分布 |
| 5 | `@ V` | `(batch, seq_len, head_dim)` | 按权重加权求和 |

### 4. 因果遮罩（Causal Mask）

语言模型在预测第 i 个 token 时，只能看到位置 0 到 i-1，不能看到未来。用一个下三角矩阵遮罩实现：

```python
mask = torch.tril(torch.ones(seq_len, seq_len))
# [[1, 0, 0, 0],
#  [1, 1, 0, 0],
#  [1, 1, 1, 0],
#  [1, 1, 1, 1]]
scores = scores.masked_fill(mask == 0, float('-inf'))
# -inf 经过 softmax 后变成 0，相当于完全忽略
```

### 5. Multi-Head Attention

一个 attention head 只能学一种关注模式。多个 head 并行运行，各自学不同的模式（比如一个关注语法，一个关注语义），最后拼接起来：

```python
# 把 embed_dim 拆成 num_heads 个 head_dim
# embed_dim = num_heads × head_dim
# 每个 head 独立做 attention，最后 concat + 线性变换
```

### 6. 为什么要除以 √d_k

Q @ K^T 的值随 d_k 增大而增大（因为是 d_k 个乘积的求和）。如果值太大，softmax 会趋近 one-hot（梯度消失）。除以 √d_k 让方差稳定在 1 附近。

## 代码示例

完整可运行的脚本见 `scripts/step5_self_attention.py`，包含：
- 手动实现单头 attention 并检查每步 shape
- 因果遮罩的效果验证
- 缩放因子的作用对比
- Multi-head attention 完整实现
- 和 Step 2 无注意力模型的效果对比

## 小结

- Self-attention = Q @ K^T 算相似度 → softmax 归一化 → 加权求和 V
- 因果遮罩让模型只看过去，不看未来
- 缩放因子 √d_k 稳定训练
- Multi-head 让模型同时学多种关注模式
- 这是 Transformer 和之前所有序列模型的核心区别

能回答以下问题就可以进入下一步：
1. Q @ K^T 的结果 shape 是什么？每个元素代表什么？
2. 因果遮罩为什么用 -inf 而不是 0？
3. 如果不做缩放，会出什么问题？
4. Multi-head 的 head 数量和 head_dim 有什么关系？
