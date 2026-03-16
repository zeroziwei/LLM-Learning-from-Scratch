"""
Step 2: 最简单的语言模型 — 不用注意力的下一个 Token 预测

在一小段文本上训练一个 Embedding → Linear 模型，
让它过拟合这段文本，然后生成新文本看看效果。

运行: python3 scripts/step2_simple_lm.py
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

# ============================================================
# 1. 数据准备：字符级 tokenization
# ============================================================

text = "to be or not to be that is the question"

chars = sorted(set(text))
vocab_size = len(chars)
char_to_id = {c: i for i, c in enumerate(chars)}
id_to_char = {i: c for c, i in char_to_id.items()}

print("词表:", chars)
print(f"词表大小: {vocab_size}")

# 编码整段文本
data = torch.tensor([char_to_id[c] for c in text], dtype=torch.long)
print(f"编码后: {data[:20]}...")
print(f"总 token 数: {len(data)}")

# ============================================================
# 2. 构造训练样本：滑动窗口，输入和目标错开一位
# ============================================================

context_len = 8  # 每次看 8 个字符

def make_batches(data, context_len):
    """从序列中提取所有可能的 (输入, 目标) 对"""
    xs, ys = [], []
    for i in range(len(data) - context_len):
        xs.append(data[i   : i + context_len])
        ys.append(data[i+1 : i + context_len + 1])
    return torch.stack(xs), torch.stack(ys)

inputs, targets = make_batches(data, context_len)
print(f"\n训练样本数: {inputs.shape[0]}")
print(f"输入 shape:  {list(inputs.shape)}")   # (num_samples, context_len)
print(f"目标 shape:  {list(targets.shape)}")   # (num_samples, context_len)

# 看一个样本
def decode(ids):
    return "".join(id_to_char[i.item()] for i in ids)

print(f"\n样本 0:")
print(f"  输入: {decode(inputs[0])!r}  →  目标: {decode(targets[0])!r}")

# ============================================================
# 3. 模型：Embedding → Linear（无注意力）
# ============================================================

class SimpleLM(nn.Module):
    """每个位置独立预测下一个 token，不看上下文"""
    def __init__(self, vocab_size, embed_dim):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.linear = nn.Linear(embed_dim, vocab_size)

    def forward(self, x):
        # x: (batch, context_len) — 整数 token ID
        emb = self.embedding(x)       # (batch, context_len, embed_dim)
        logits = self.linear(emb)     # (batch, context_len, vocab_size)
        return logits

embed_dim = 32
model = SimpleLM(vocab_size, embed_dim)

# 验证形状
sample_logits = model(inputs[:2])
print(f"\n模型结构: Embedding({vocab_size}, {embed_dim}) → Linear({embed_dim}, {vocab_size})")
print(f"输入 shape:  {list(inputs[:2].shape)}")
print(f"输出 shape:  {list(sample_logits.shape)}")

# ============================================================
# 4. 训练：过拟合这段文本
# ============================================================

optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

print(f"\n{'step':>5}  {'loss':>8}")
print("-" * 16)

for step in range(301):
    logits = model(inputs)  # (num_samples, context_len, vocab_size)

    # cross_entropy 要求: (N, C) 和 (N,)
    loss = F.cross_entropy(
        logits.view(-1, vocab_size),   # (num_samples * context_len, vocab_size)
        targets.view(-1)               # (num_samples * context_len,)
    )

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if step % 50 == 0:
        print(f"{step:5d}  {loss.item():8.4f}")

# ============================================================
# 5. 生成文本
# ============================================================

def generate(model, start_char, length=50):
    model.eval()
    input_ids = torch.tensor([[char_to_id[start_char]]], dtype=torch.long)

    for _ in range(length):
        # 只取最后 context_len 个 token（或更少）
        context = input_ids[:, -context_len:]
        logits = model(context)
        next_logits = logits[:, -1, :]       # 最后一个位置的预测
        probs = F.softmax(next_logits, dim=-1)
        next_id = torch.multinomial(probs, 1) # 按概率采样
        input_ids = torch.cat([input_ids, next_id], dim=1)

    model.train()
    return decode(input_ids[0])

print(f"\n生成文本（起始='t'）:")
for i in range(3):
    print(f"  [{i+1}] {generate(model, 't', 40)!r}")

# ============================================================
# 6. 分析：这个模型的局限
# ============================================================

print(f"\n--- 分析 ---")
print(f"这个模型每个位置只看自己的 embedding，不看前面的 token。")
print(f"它能学到的只是字符级的统计规律（比如 't' 后面常跟 'h' 或 'o'）。")
print(f"它无法学到 'to be' 这样的多字符模式。")
print(f"→ 这就是为什么我们需要注意力机制：让每个位置能看到前面的 token。")
