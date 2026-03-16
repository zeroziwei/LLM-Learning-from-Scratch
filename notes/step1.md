# Step 1: PyTorch 基础 — 张量、形状与矩阵乘法

## 目标

理解 PyTorch 中最基本的数据结构 **tensor（张量）**，能够创建、变形、做矩阵运算，并理解自动求导的工作方式。这些是后续所有步骤的地基。

## 核心概念

### 1. Tensor（张量）

张量就是多维数组。PyTorch 里一切数据都是张量：输入、权重、输出、梯度。

```python
import torch

# 标量 (0维), 向量 (1维), 矩阵 (2维), 3维张量
scalar = torch.tensor(3.14)          # shape: ()
vector = torch.tensor([1, 2, 3])     # shape: (3,)
matrix = torch.tensor([[1, 2],
                        [3, 4]])     # shape: (2, 2)
cube   = torch.randn(2, 3, 4)       # shape: (2, 3, 4)
```

关键：永远关注 `.shape`，它告诉你数据的维度和大小。

### 2. Shape（形状）

形状是理解数据流的核心。每一步操作前后都要检查形状。

```python
x = torch.randn(3, 4)  # 3行4列
print(x.shape)          # torch.Size([3, 4])

# 变形：元素总数不变，维度重新排列
y = x.view(4, 3)        # 变成4行3列
z = x.view(12)          # 展平成一维
w = x.unsqueeze(0)      # 加一个维度 → shape: (1, 3, 4)
```

### 3. 矩阵乘法（matmul）

矩阵乘法是神经网络的核心运算。线性层本质上就是 `y = x @ W + b`。

```python
# (3, 4) @ (4, 5) → (3, 5)
a = torch.randn(3, 4)
b = torch.randn(4, 5)
c = a @ b               # 等价于 torch.matmul(a, b)
print(c.shape)           # torch.Size([3, 5])
```

规则：`(m, n) @ (n, k) → (m, k)`，中间维度 n 必须匹配。

### 4. 自动求导（Autograd）

PyTorch 能自动计算梯度。设置 `requires_grad=True`，做完前向计算后调用 `.backward()`，梯度就存在 `.grad` 里。

```python
x = torch.tensor(3.0, requires_grad=True)
y = x ** 2 + 2 * x + 1   # y = x² + 2x + 1
y.backward()               # 反向传播
print(x.grad)              # dy/dx = 2x + 2 = 8.0
```

### 5. nn.Module 与线性层

`nn.Module` 是 PyTorch 构建模型的基类。最简单的模块是线性层。

```python
import torch.nn as nn

linear = nn.Linear(4, 3)  # 输入维度4，输出维度3
x = torch.randn(2, 4)     # batch=2, 特征=4
y = linear(x)             # shape: (2, 3)
# 内部做的就是: y = x @ W.T + b
# W.shape = (3, 4), b.shape = (3,)
```

### 6. 梯度下降（最小化损失）

训练的本质：算损失 → 求梯度 → 更新参数 → 重复。

```python
model = nn.Linear(1, 1)
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

for step in range(100):
    x = torch.tensor([[2.0]])
    target = torch.tensor([[4.0]])

    pred = model(x)
    loss = (pred - target) ** 2   # MSE

    optimizer.zero_grad()          # 清除旧梯度
    loss.backward()                # 计算新梯度
    optimizer.step()               # 更新参数
```

## 代码示例

完整可运行的脚本见 `scripts/step1_tensor_basics.py`。

## 小结

- 张量是一切的基础，`.shape` 是你最好的调试工具
- 矩阵乘法 `@` 是神经网络的核心运算，注意维度匹配规则
- `requires_grad=True` + `.backward()` 实现自动求导
- `nn.Module` 封装参数和前向计算
- 训练循环 = 前向 → 损失 → 反向 → 更新

能回答以下问题就可以进入下一步：
1. `torch.randn(2, 3, 4)` 的 shape 是什么？
2. `(2, 3) @ (3, 5)` 的结果 shape 是什么？
3. `y = x ** 2` 对 `x=3` 的梯度是多少？
4. `nn.Linear(10, 5)` 的权重矩阵 shape 是什么？
