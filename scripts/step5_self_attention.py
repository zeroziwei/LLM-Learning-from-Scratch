"""
Step 5: Self-Attention — 从零实现

从最简单的单头 attention 开始，逐步加入因果遮罩和 multi-head，
每一步都打印张量 shape，最后和 Step 2 的无注意力模型对比效果。

运行: python3 scripts/step5_self_attention.py
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

# ============================================================
# 1. 单头 Self-Attention（手动实现，无遮罩）
# ============================================================

print("=" * 60)
print("1. 单头 Self-Attention — 逐步拆解")
print("=" * 60)

batch, seq_len, embed_dim = 2, 5, 16
head_dim = 16

x = torch.randn(batch, seq_len, embed_dim)
print(f"  输入 x:  {list(x.shape)}")

# Q, K, V 线性变换
W_q = nn.Linear(embed_dim, head_dim, bias=False)
W_k = nn.Linear(embed_dim, head_dim, bias=False)
W_v = nn.Linear(embed_dim, head_dim, bias=False)

Q = W_q(x)  # (batch, seq_len, head_dim)
K = W_k(x)
V = W_v(x)
print(f"  Q shape: {list(Q.shape)}")
print(f"  K shape: {list(K.shape)}")
print(f"  V shape: {list(V.shape)}")

# Step a: Q @ K^T → 注意力分数
scores = Q @ K.transpose(-2, -1)  # (batch, seq_len, seq_len)
print(f"\n  Q @ K^T shape: {list(scores.shape)}")
print(f"  含义: scores[b][i][j] = 位置 i 对位置 j 的关注程度")

# Step b: 缩放
scores_scaled = scores / math.sqrt(head_dim)
print(f"  缩放后 shape:  {list(scores_scaled.shape)}  (除以 √{head_dim} = {math.sqrt(head_dim):.1f})")

# Step c: softmax → 注意力权重
weights = F.softmax(scores_scaled, dim=-1)  # (batch, seq_len, seq_len)
print(f"  softmax 后:    {list(weights.shape)}")
print(f"  每行求和 = 1:  {weights[0, 0].sum().item():.4f}")

# Step d: 加权求和 V
output = weights @ V  # (batch, seq_len, head_dim)
print(f"  weights @ V:   {list(output.shape)}")
print(f"\n  完整流程: x → Q,K,V → Q@K^T/√d → softmax → @V → output")

# ============================================================
# 2. 因果遮罩（Causal Mask）
# ============================================================

print()
print("=" * 60)
print("2. 因果遮罩 — 只看过去，不看未来")
print("=" * 60)

# 创建下三角遮罩
mask = torch.tril(torch.ones(seq_len, seq_len))
print(f"  遮罩矩阵 ({seq_len}×{seq_len}):")
for row in range(seq_len):
    print(f"    {mask[row].int().tolist()}")

# 应用遮罩
scores_masked = scores_scaled.masked_fill(mask == 0, float('-inf'))
weights_masked = F.softmax(scores_masked, dim=-1)

print(f"\n  位置 0 的注意力权重 (只能看自己):")
print(f"    {weights_masked[0, 0].detach().tolist()}")
print(f"  位置 2 的注意力权重 (能看 0,1,2):")
w2 = weights_masked[0, 2].detach()
print(f"    {[f'{v:.3f}' for v in w2.tolist()]}")
print(f"  位置 4 的注意力权重 (能看 0,1,2,3,4):")
w4 = weights_masked[0, 4].detach()
print(f"    {[f'{v:.3f}' for v in w4.tolist()]}")

output_causal = weights_masked @ V
print(f"\n  因果 attention 输出 shape: {list(output_causal.shape)}")

# ============================================================
# 3. 缩放因子的作用
# ============================================================

print()
print("=" * 60)
print("3. 为什么要除以 √d_k")
print("=" * 60)

# 用大的 head_dim 来放大效果
big_dim = 256
Q_big = torch.randn(1, 4, big_dim)
K_big = torch.randn(1, 4, big_dim)

raw = Q_big @ K_big.transpose(-2, -1)
scaled = raw / math.sqrt(big_dim)

print(f"  head_dim = {big_dim}")
print(f"  未缩放 — 分数范围: [{raw.min().item():.1f}, {raw.max().item():.1f}]")
print(f"  缩放后 — 分数范围: [{scaled.min().item():.1f}, {scaled.max().item():.1f}]")

w_raw = F.softmax(raw, dim=-1)
w_scaled = F.softmax(scaled, dim=-1)
print(f"  未缩放 softmax (趋近 one-hot): {[f'{v:.4f}' for v in w_raw[0,0].tolist()]}")
print(f"  缩放后 softmax (更均匀):       {[f'{v:.4f}' for v in w_scaled[0,0].tolist()]}")
print(f"  → 不缩放时 softmax 几乎只关注一个位置，梯度会消失")

# ============================================================
# 4. Multi-Head Attention
# ============================================================

print()
print("=" * 60)
print("4. Multi-Head Attention 完整实现")
print("=" * 60)


class MultiHeadAttention(nn.Module):
    def __init__(self, embed_dim, num_heads):
        super().__init__()
        assert embed_dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        self.W_qkv = nn.Linear(embed_dim, 3 * embed_dim, bias=False)
        self.W_out = nn.Linear(embed_dim, embed_dim, bias=False)

    def forward(self, x):
        B, T, C = x.shape
        # 一次性算出 Q, K, V
        qkv = self.W_qkv(x)                          # (B, T, 3*C)
        Q, K, V = qkv.chunk(3, dim=-1)                # 各 (B, T, C)

        # 拆成多个 head: (B, T, C) → (B, num_heads, T, head_dim)
        Q = Q.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        # Scaled dot-product attention with causal mask
        scores = Q @ K.transpose(-2, -1) / math.sqrt(self.head_dim)
        mask = torch.tril(torch.ones(T, T, device=x.device))
        scores = scores.masked_fill(mask == 0, float('-inf'))
        weights = F.softmax(scores, dim=-1)            # (B, H, T, T)
        out = weights @ V                              # (B, H, T, head_dim)

        # 合并所有 head: (B, H, T, head_dim) → (B, T, C)
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.W_out(out)


embed_dim = 32
num_heads = 4
mha = MultiHeadAttention(embed_dim, num_heads)

x = torch.randn(2, 8, embed_dim)
out = mha(x)

print(f"  配置: embed_dim={embed_dim}, num_heads={num_heads}, "
      f"head_dim={embed_dim // num_heads}")
print(f"  输入:  {list(x.shape)}")
print(f"  输出:  {list(out.shape)}")
total = sum(p.numel() for p in mha.parameters())
print(f"  参数量: {total}  (W_qkv: {embed_dim*3*embed_dim}, W_out: {embed_dim*embed_dim})")

# 验证 shape 变换过程
print(f"\n  内部 shape 变换:")
print(f"    x:           (B, T, C)         = (2, 8, {embed_dim})")
print(f"    Q,K,V:       (B, T, C)         = (2, 8, {embed_dim})")
print(f"    拆 head 后:  (B, H, T, d_head) = (2, {num_heads}, 8, {embed_dim//num_heads})")
print(f"    scores:      (B, H, T, T)      = (2, {num_heads}, 8, 8)")
print(f"    合并 head:   (B, T, C)         = (2, 8, {embed_dim})")

# ============================================================
# 5. 对比实验：有 attention vs 无 attention
# ============================================================

print()
print("=" * 60)
print("5. 对比: 有 attention vs 无 attention 的语言模型")
print("=" * 60)

# 准备数据（复用 Step 2 的方式）
text = "to be or not to be that is the question"
chars = sorted(set(text))
vocab_size = len(chars)
c2i = {c: i for i, c in enumerate(chars)}
i2c = {i: c for c, i in c2i.items()}
data = torch.tensor([c2i[c] for c in text])

ctx = 8
xs, ys = [], []
for i in range(len(data) - ctx):
    xs.append(data[i:i+ctx])
    ys.append(data[i+1:i+ctx+1])
inputs, targets = torch.stack(xs), torch.stack(ys)


class NoAttentionLM(nn.Module):
    """Step 2 的模型：每个位置独立预测"""
    def __init__(self, vocab_size, embed_dim):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, embed_dim)
        self.linear = nn.Linear(embed_dim, vocab_size)

    def forward(self, x):
        return self.linear(self.emb(x))


class AttentionLM(nn.Module):
    """加了 self-attention 的模型"""
    def __init__(self, vocab_size, embed_dim, num_heads, max_len):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, embed_dim)
        self.pos_emb = nn.Embedding(max_len, embed_dim)
        self.attn = MultiHeadAttention(embed_dim, num_heads)
        self.linear = nn.Linear(embed_dim, vocab_size)

    def forward(self, x):
        B, T = x.shape
        tok = self.tok_emb(x)
        pos = self.pos_emb(torch.arange(T, device=x.device))
        h = self.attn(tok + pos)
        return self.linear(h)


edim = 32
model_no_attn = NoAttentionLM(vocab_size, edim)
model_attn = AttentionLM(vocab_size, edim, num_heads=4, max_len=ctx)

# 训练两个模型
def train_model(model, name, steps=500):
    opt = torch.optim.Adam(model.parameters(), lr=0.005)
    losses = []
    for step in range(steps):
        logits = model(inputs)
        loss = F.cross_entropy(logits.view(-1, vocab_size), targets.view(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 100 == 0 or step == steps - 1:
            losses.append(loss.item())
            if step % 100 == 0:
                print(f"    [{name}] step {step:3d}: loss = {loss.item():.4f}")
    return losses[-1]

print()
final_no = train_model(model_no_attn, "无 attention")
print()
final_attn = train_model(model_attn, "有 attention")

print(f"\n  最终 loss 对比:")
print(f"    无 attention: {final_no:.4f}")
print(f"    有 attention: {final_attn:.4f}")
print(f"    → attention 模型能利用上下文，loss 更低")

# 生成对比
def generate(model, start, length=40):
    model.eval()
    ids = torch.tensor([[c2i[start]]])
    for _ in range(length):
        context = ids[:, -ctx:]
        logits = model(context)
        probs = F.softmax(logits[:, -1, :], dim=-1)
        nxt = torch.multinomial(probs, 1)
        ids = torch.cat([ids, nxt], dim=1)
    model.train()
    return "".join(i2c[i.item()] for i in ids[0])

print(f"\n  生成文本 (起始='t'):")
print(f"    无 attention: {generate(model_no_attn, 't')!r}")
print(f"    有 attention: {generate(model_attn, 't')!r}")
