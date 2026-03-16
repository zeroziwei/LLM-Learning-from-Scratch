"""
Step 1: PyTorch 基础 — 张量、形状、矩阵乘法、自动求导、线性层

运行: python scripts/step1_tensor_basics.py
"""
import torch
import torch.nn as nn

print("=" * 50)
print("1. 创建张量并观察 shape")
print("=" * 50)

scalar = torch.tensor(3.14)
vector = torch.tensor([1.0, 2.0, 3.0])
matrix = torch.randn(2, 3)
cube = torch.randn(2, 3, 4)

for name, t in [("scalar", scalar), ("vector", vector),
                ("matrix", matrix), ("cube", cube)]:
    print(f"  {name:8s} → shape: {str(t.shape):20s} ndim: {t.ndim}")

print()
print("=" * 50)
print("2. 形状变换")
print("=" * 50)

x = torch.randn(3, 4)
print(f"  原始:       {x.shape}")
print(f"  view(4,3):  {x.view(4, 3).shape}")
print(f"  view(12):   {x.view(12).shape}")
print(f"  unsqueeze:  {x.unsqueeze(0).shape}")  # 在最前面加一维

print()
print("=" * 50)
print("3. 矩阵乘法")
print("=" * 50)

a = torch.randn(3, 4)
b = torch.randn(4, 5)
c = a @ b
print(f"  ({list(a.shape)}) @ ({list(b.shape)}) → {list(c.shape)}")
# 验证: 手动用 for 循环算第一个元素
manual = sum(a[0, k] * b[k, 0] for k in range(4))
print(f"  c[0,0] = {c[0,0].item():.4f}  (手动验证: {manual.item():.4f})")

print()
print("=" * 50)
print("4. 自动求导")
print("=" * 50)

x = torch.tensor(3.0, requires_grad=True)
y = x ** 2 + 2 * x + 1   # y = x² + 2x + 1, dy/dx = 2x + 2
y.backward()
print(f"  x = {x.item()}")
print(f"  y = x² + 2x + 1 = {y.item()}")
print(f"  dy/dx = 2x + 2 = {x.grad.item()}  (期望: {2*3+2})")

print()
print("=" * 50)
print("5. nn.Linear 线性层")
print("=" * 50)

linear = nn.Linear(4, 3)  # 输入4维 → 输出3维
print(f"  权重 W shape: {linear.weight.shape}")   # (out, in) = (3, 4)
print(f"  偏置 b shape: {linear.bias.shape}")      # (3,)

x = torch.randn(2, 4)  # batch=2
y = linear(x)
print(f"  输入 shape:   {list(x.shape)}")
print(f"  输出 shape:   {list(y.shape)}")

# 手动验证: y = x @ W^T + b
y_manual = x @ linear.weight.T + linear.bias
print(f"  手动计算匹配:  {torch.allclose(y, y_manual)}")

print()
print("=" * 50)
print("6. 梯度下降 — 学习 y = 2x")
print("=" * 50)

model = nn.Linear(1, 1)
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

for step in range(200):
    x = torch.tensor([[2.0]])
    target = torch.tensor([[4.0]])  # y = 2x → 2*2 = 4

    pred = model(x)
    loss = (pred - target) ** 2

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if step % 50 == 0 or step == 199:
        w = model.weight.item()
        b = model.bias.item()
        print(f"  step {step:3d}: loss={loss.item():.4f}  "
              f"w={w:.4f}  b={b:.4f}  pred={pred.item():.4f}")

print(f"\n  最终学到: y ≈ {model.weight.item():.2f} * x + {model.bias.item():.2f}")
print(f"  目标:     y = 2.00 * x + 0.00")

print()
print("✓ Step 1 完成！所有基础概念已验证。")
