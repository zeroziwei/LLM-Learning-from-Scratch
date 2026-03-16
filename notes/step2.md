# Step 2: 最简单的语言模型 — 不用注意力的下一个 Token 预测

## 目标

搭建一个能在小数据上过拟合的语言模型。不用注意力机制，只用 Embedding + Linear，理解语言建模的核心流程：输入一串 token，预测下一个 token。

## 核心概念

### 1. 语言模型在做什么

给定前面的 token 序列，预测下一个 token 的概率分布。

```
输入:  "我 喜 欢 吃"
目标:  "喜 欢 吃 苹"
```

每个位置都在预测"下一个是什么"。训练数据就是把原始序列错开一位。

### 2. 字符级 Tokenization

最简单的 tokenizer：每个字符就是一个 token，用字典映射成整数 ID。

```python
text = "hello world"
chars = sorted(set(text))           # 去重排序
char_to_id = {c: i for i, c in enumerate(chars)}  # {'h': 3, 'e': 1, ...}
id_to_char = {i: c for c, i in char_to_id.items()}

tokens = [char_to_id[c] for c in text]  # [3, 1, 4, 4, 5, ...]
```

词表大小 `vocab_size = len(chars)`，这就是模型需要处理的"类别数"。

### 3. 训练数据的构造

从 token 序列中取固定长度的窗口，输入和目标错开一位：

```python
context_len = 4
# tokens: [3, 1, 4, 4, 5, 0, 7, 5, 6, 4, 1]
# 第一个样本: 输入 [3,1,4,4]  目标 [1,4,4,5]
# 第二个样本: 输入 [1,4,4,5]  目标 [4,4,5,0]
```

### 4. 模型结构（无注意力）

最简单的方案：每个位置独立预测，不看其他位置。

```
token_id → Embedding(vocab_size, embed_dim) → Linear(embed_dim, vocab_size) → logits
```

- 输入 shape: `(batch, context_len)` — 整数 ID
- Embedding 后: `(batch, context_len, embed_dim)` — 每个 token 变成向量
- Linear 后: `(batch, context_len, vocab_size)` — 每个位置输出词表大小的 logits

这个模型每个位置只看自己的 embedding，完全不看上下文。它能学到的只是"某个字符后面最常跟什么"，但这已经足够理解训练流程了。

### 5. 损失函数：Cross-Entropy

把 logits 和目标 token ID 传给 `nn.CrossEntropyLoss`。它内部做 softmax 再算负对数似然。

```python
# logits: (batch * context_len, vocab_size)
# targets: (batch * context_len,)
loss = F.cross_entropy(logits.view(-1, vocab_size), targets.view(-1))
```

注意要先 reshape 成二维，这是 PyTorch 的要求。

### 6. 文本生成（推理）

从一个起始字符开始，反复预测下一个 token：

```python
for _ in range(length):
    logits = model(input_ids)        # 前向
    next_logits = logits[:, -1, :]   # 取最后一个位置的输出
    next_id = next_logits.argmax(-1) # 选概率最大的
    input_ids = torch.cat([input_ids, next_id.unsqueeze(1)], dim=1)
```

## 代码示例

完整可运行的脚本见 `scripts/step2_simple_lm.py`。

## 小结

- 语言模型的任务 = 给定前文，预测下一个 token
- 训练数据 = 原始序列错开一位（输入 vs 目标）
- 最简单的模型：Embedding → Linear，每个位置独立预测
- Cross-entropy loss 衡量预测分布和真实 token 的差距
- 这个模型没有上下文感知能力，这正是后续引入注意力的动机

能回答以下问题就可以进入下一步：
1. 为什么输入和目标要错开一位？
2. `cross_entropy` 的输入 shape 要求是什么？
3. 这个模型为什么无法学到"上下文"信息？
4. 生成时为什么只取最后一个位置的 logits？
