"""
Step 4: Embedding 与位置编码

理解 Token Embedding 的查表本质，实现两种位置编码，
验证 token_emb + pos_emb 构成 Transformer 的输入。

运行: python3 scripts/step4_embedding.py
"""
import torch
import torch.nn as nn
import math

# ============================================================
# 1. Token Embedding = 查找表
# ============================================================

print("=" * 55)
print("1. Token Embedding 的本质")
print("=" * 55)

vocab_size = 10
embed_dim = 4

emb = nn.Embedding(vocab_size, embed_dim)
print(f"  Embedding 权重 shape: {list(emb.weight.shape)}")
print(f"  参数量: {vocab_size} × {embed_dim} = {vocab_size * embed_dim}")

# 输入一组 token ID
x = torch.tensor([2, 5, 7])
out = emb(x)
print(f"\n  输入 token IDs: {x.tolist()}")
print(f"  输出 shape:     {list(out.shape)}")

# 验证：输出就是权重矩阵的对应行
print(f"\n  emb(2) == emb.weight[2]: {torch.equal(out[0], emb.weight[2])}")
print(f"  emb(5) == emb.weight[5]: {torch.equal(out[1], emb.weight[5])}")
print(f"  → Embedding 就是用 ID 做索引的查表操作")

# ============================================================
# 2. 没有位置信息的问题
# ============================================================

print()
print("=" * 55)
print("2. 没有位置编码会怎样")
print("=" * 55)

# 两个不同顺序的序列
seq_a = torch.tensor([3, 7, 1])  # "cat sat on"
seq_b = torch.tensor([7, 1, 3])  # "sat on cat"

emb_a = emb(seq_a)  # (3, 4)
emb_b = emb(seq_b)  # (3, 4)

# 它们包含完全相同的向量，只是顺序不同
print(f"  序列 A: {seq_a.tolist()}  → embedding 行的集合: {{3, 7, 1}}")
print(f"  序列 B: {seq_b.tolist()}  → embedding 行的集合: {{7, 1, 3}}")
print(f"  如果对 embedding 求和: A={emb_a.sum().item():.4f}, B={emb_b.sum().item():.4f}")
print(f"  求和相等: {torch.allclose(emb_a.sum(), emb_b.sum())}")
print(f"  → 不加位置信息，模型无法区分不同顺序的序列")

# ============================================================
# 3. 可学习的位置编码（GPT-2 方案）
# ============================================================

print()
print("=" * 55)
print("3. 可学习的位置编码 (Learned)")
print("=" * 55)

max_seq_len = 16
embed_dim = 32

token_emb = nn.Embedding(vocab_size, embed_dim)
pos_emb = nn.Embedding(max_seq_len, embed_dim)

# 模拟一个 batch
batch_size = 2
seq_len = 8
token_ids = torch.randint(0, vocab_size, (batch_size, seq_len))

# 位置索引: [0, 1, 2, ..., seq_len-1]
positions = torch.arange(seq_len).unsqueeze(0).expand(batch_size, -1)

t_emb = token_emb(token_ids)   # (batch, seq_len, embed_dim)
p_emb = pos_emb(positions)     # (batch, seq_len, embed_dim)
x = t_emb + p_emb              # 逐元素相加

print(f"  token_ids shape:   {list(token_ids.shape)}")
print(f"  positions shape:   {list(positions.shape)}")
print(f"  positions[0]:      {positions[0].tolist()}")
print(f"  token_emb shape:   {list(t_emb.shape)}")
print(f"  pos_emb shape:     {list(p_emb.shape)}")
print(f"  相加后 shape:      {list(x.shape)}")
print(f"  参数量: token={vocab_size*embed_dim} + pos={max_seq_len*embed_dim}"
      f" = {vocab_size*embed_dim + max_seq_len*embed_dim}")

# 验证：同一个 token 在不同位置得到不同的向量
same_token = torch.tensor([[3, 3, 3, 3, 3, 3, 3, 3]])
same_t_emb = token_emb(same_token)
same_p_emb = pos_emb(torch.arange(8).unsqueeze(0))
same_x = same_t_emb + same_p_emb

print(f"\n  同一个 token (ID=3) 在 8 个位置:")
print(f"  token_emb 全相同: {torch.equal(same_t_emb[0,0], same_t_emb[0,3])}")
print(f"  加上 pos 后不同:  {torch.equal(same_x[0,0], same_x[0,3])}")
print(f"  → 位置编码让模型能区分同一 token 在不同位置的含义")

# ============================================================
# 4. 正弦位置编码（原始 Transformer 方案）
# ============================================================

print()
print("=" * 55)
print("4. 正弦位置编码 (Sinusoidal)")
print("=" * 55)

def sinusoidal_encoding(max_len, d_model):
    """
    PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
    """
    pe = torch.zeros(max_len, d_model)
    pos = torch.arange(max_len).unsqueeze(1).float()       # (max_len, 1)
    div = torch.exp(torch.arange(0, d_model, 2).float()
                    * (-math.log(10000.0) / d_model))       # (d_model/2,)

    pe[:, 0::2] = torch.sin(pos * div)  # 偶数维度用 sin
    pe[:, 1::2] = torch.cos(pos * div)  # 奇数维度用 cos
    return pe

pe = sinusoidal_encoding(max_seq_len, embed_dim)
print(f"  正弦编码 shape: {list(pe.shape)}")
print(f"  不需要学习，由公式直接生成")

# 观察：不同位置的编码确实不同
print(f"\n  位置 0 前 8 维: {pe[0, :8].tolist()}")
print(f"  位置 1 前 8 维: {pe[1, :8].tolist()}")
print(f"  位置 2 前 8 维: {pe[2, :8].tolist()}")

# 观察：相邻位置的余弦相似度高，远距离的低
def cosine_sim(a, b):
    return (a @ b) / (a.norm() * b.norm())

print(f"\n  余弦相似度:")
print(f"    pos 0 vs pos 1:  {cosine_sim(pe[0], pe[1]).item():.4f}")
print(f"    pos 0 vs pos 2:  {cosine_sim(pe[0], pe[2]).item():.4f}")
print(f"    pos 0 vs pos 8:  {cosine_sim(pe[0], pe[8]).item():.4f}")
print(f"    pos 0 vs pos 15: {cosine_sim(pe[0], pe[15]).item():.4f}")
print(f"  → 距离越远，相似度越低，模型能感知相对距离")

# ============================================================
# 5. 两种方案对比
# ============================================================

print()
print("=" * 55)
print("5. 对比总结")
print("=" * 55)

print(f"""
  {'':20s} {'可学习 (GPT-2)':>18s}  {'正弦 (Transformer)':>18s}
  {'参数量':20s} {'max_len × d':>18s}  {'0':>18s}
  {'能否泛化到更长序列':20s} {'不能':>18s}  {'能':>18s}
  {'灵活性':20s} {'高':>18s}  {'固定模式':>18s}
  {'实际效果':20s} {'略好':>18s}  {'接近':>18s}
""")

# ============================================================
# 6. 完整的 Embedding 层（GPT-2 风格）
# ============================================================

print("=" * 55)
print("6. 完整的 GPT-2 风格 Embedding 层")
print("=" * 55)

class GPT2Embedding(nn.Module):
    def __init__(self, vocab_size, embed_dim, max_seq_len):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, embed_dim)
        self.pos_emb = nn.Embedding(max_seq_len, embed_dim)

    def forward(self, token_ids):
        batch, seq_len = token_ids.shape
        positions = torch.arange(seq_len, device=token_ids.device)
        return self.token_emb(token_ids) + self.pos_emb(positions)

embedding = GPT2Embedding(vocab_size=1000, embed_dim=64, max_seq_len=128)
token_ids = torch.randint(0, 1000, (4, 20))  # batch=4, seq_len=20
x = embedding(token_ids)

total_params = sum(p.numel() for p in embedding.parameters())
print(f"  输入:  token_ids {list(token_ids.shape)}")
print(f"  输出:  {list(x.shape)}")
print(f"  参数量: token={1000*64} + pos={128*64} = {total_params}")
print(f"\n  这就是 Transformer 每一层接收到的输入。")
print(f"  下一步: Self-Attention 会在这些向量之间建立联系。")
