"""
Step 3: Tokenization — 从零实现 BPE (Byte Pair Encoding)

从字符级 tokenizer 出发，然后手写一个完整的 BPE tokenizer，
理解 GPT-2 分词的核心算法。

运行: python3 scripts/step3_tokenizer.py
"""

# ============================================================
# 1. 字符级 tokenizer（回顾 Step 2）
# ============================================================

print("=" * 55)
print("1. 字符级 Tokenizer")
print("=" * 55)

text = "to be or not to be that is the question"

chars = sorted(set(text))
char_to_id = {c: i for i, c in enumerate(chars)}
id_to_char = {i: c for c, i in char_to_id.items()}

char_tokens = [char_to_id[c] for c in text]
print(f"  文本:     {text!r}")
print(f"  词表大小: {len(chars)}")
print(f"  序列长度: {len(char_tokens)}")
print(f"  编码:     {char_tokens[:15]}...")

# ============================================================
# 2. BPE 训练：学习合并规则
# ============================================================

print()
print("=" * 55)
print("2. BPE 训练过程")
print("=" * 55)

def get_pair_counts(token_lists):
    """统计所有相邻 token 对的出现次数"""
    counts = {}
    for tokens in token_lists:
        for i in range(len(tokens) - 1):
            pair = (tokens[i], tokens[i + 1])
            counts[pair] = counts.get(pair, 0) + 1
    return counts

def merge_pair(token_lists, pair, new_token):
    """在所有序列中，把指定的 pair 合并成 new_token"""
    result = []
    for tokens in token_lists:
        merged = []
        i = 0
        while i < len(tokens):
            if i < len(tokens) - 1 and tokens[i] == pair[0] and tokens[i+1] == pair[1]:
                merged.append(new_token)
                i += 2
            else:
                merged.append(tokens[i])
                i += 1
        result.append(merged)
    return result

# 训练语料
corpus = [
    "the cat sat on the mat",
    "the dog sat on the log",
    "the cat and the dog",
]

# 初始化：每个字符是一个 token
all_chars = sorted(set("".join(corpus)))
vocab = {c: i for i, c in enumerate(all_chars)}
next_id = len(vocab)

# 把语料编码成字符级 token 列表
token_lists = [[vocab[c] for c in sentence] for sentence in corpus]

print(f"  初始词表: {list(vocab.keys())}")
print(f"  初始词表大小: {len(vocab)}")
print(f"  初始序列长度: {[len(t) for t in token_lists]}")

# BPE 训练：反复合并最高频的 pair
num_merges = 10
merges = []  # 记录合并规则: [(pair, new_id), ...]
id_to_token = {i: c for c, i in vocab.items()}

print(f"\n  执行 {num_merges} 轮合并:\n")

for step in range(num_merges):
    counts = get_pair_counts(token_lists)
    if not counts:
        break

    # 找出现次数最多的 pair
    best_pair = max(counts, key=counts.get)
    best_count = counts[best_pair]

    # 创建新 token
    new_token_str = id_to_token[best_pair[0]] + id_to_token[best_pair[1]]
    id_to_token[next_id] = new_token_str
    merges.append((best_pair, next_id))

    # 执行合并
    token_lists = merge_pair(token_lists, best_pair, next_id)

    pair_str = f"'{id_to_token[best_pair[0]]}' + '{id_to_token[best_pair[1]]}'"
    print(f"    轮 {step+1:2d}: 合并 {pair_str:20s} → '{new_token_str}'"
          f"  (出现 {best_count} 次, 新ID={next_id})")

    next_id += 1

print(f"\n  最终词表大小: {len(id_to_token)}")
print(f"  最终序列长度: {[len(t) for t in token_lists]}")

# ============================================================
# 3. BPE 编码：对新文本应用合并规则
# ============================================================

print()
print("=" * 55)
print("3. BPE 编码（对新文本）")
print("=" * 55)

def bpe_encode(text, vocab, merges, id_to_token):
    """用学到的合并规则编码新文本"""
    # 先转成字符级 token
    tokens = [vocab[c] for c in text]

    # 按顺序应用每条合并规则
    for pair, new_id in merges:
        merged = []
        i = 0
        while i < len(tokens):
            if i < len(tokens) - 1 and tokens[i] == pair[0] and tokens[i+1] == pair[1]:
                merged.append(new_id)
                i += 2
            else:
                merged.append(tokens[i])
                i += 1
        tokens = merged

    return tokens

def bpe_decode(token_ids, id_to_token):
    """把 token ID 列表解码回文本"""
    return "".join(id_to_token[i] for i in token_ids)

test_text = "the cat on the dog"
encoded = bpe_encode(test_text, vocab, merges, id_to_token)
decoded = bpe_decode(encoded, id_to_token)

print(f"  原文:     {test_text!r}")
print(f"  编码:     {encoded}")
print(f"  token:    {[id_to_token[i] for i in encoded]}")
print(f"  解码:     {decoded!r}")
print(f"  互逆验证: {decoded == test_text}")

# 对比字符级
char_len = len(test_text)
bpe_len = len(encoded)
print(f"\n  字符级序列长度: {char_len}")
print(f"  BPE 序列长度:   {bpe_len}")
print(f"  压缩比:         {char_len / bpe_len:.1f}x")

# ============================================================
# 4. 观察：不同文本的 BPE 编码
# ============================================================

print()
print("=" * 55)
print("4. 更多编码示例")
print("=" * 55)

examples = [
    "the cat",
    "the dog sat",
    "on the mat",
    "dog and cat",
]

for ex in examples:
    enc = bpe_encode(ex, vocab, merges, id_to_token)
    toks = [id_to_token[i] for i in enc]
    print(f"  {ex!r:20s} → {toks}")

# ============================================================
# 5. 总结
# ============================================================

print()
print("=" * 55)
print("5. 总结")
print("=" * 55)
print(f"  BPE 训练 = 反复统计最高频相邻对并合并")
print(f"  BPE 编码 = 按训练时的合并顺序依次应用规则")
print(f"  BPE 解码 = 把 token 字符串拼接起来")
print(f"  合并规则数量决定了词表大小: 初始字符数 + 合并次数")
print(f"  本例: {len(all_chars)} 个字符 + {num_merges} 次合并 = {len(id_to_token)} 个 token")
print(f"\n  GPT-2 的做法完全一样，只是:")
print(f"  - 初始 token 是 256 个字节（而非字符）")
print(f"  - 合并次数约 5 万次 → 词表 50257")
print(f"  - 编码前先按正则拆分单词，避免跨词合并")
