import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
import os

# 设置随机种子
torch.manual_seed(42)

# ========== 参数配置 ==========
# 原始参数配置
original_config = {
    'batch_size': 64,
    'block_size': 256,
    'n_embd': 384,
    'max_iters': 2000,
    'learning_rate': 3e-4,
    'n_head': 6,
    'n_layer': 6,
    'dropout': 0.2,
    'eval_interval': 500,
    'eval_iters': 200
}

# 修改后的参数配置（修改batch_size和learning_rate）
modified_config = {
    'batch_size': 128,      # 从64改为128
    'block_size': 256,
    'n_embd': 384,
    'max_iters': 2000,
    'learning_rate': 1e-3,  # 从3e-4改为1e-3
    'n_head': 6,
    'n_layer': 6,
    'dropout': 0.2,
    'eval_interval': 500,
    'eval_iters': 200
}

# ========== 数据准备 ==========
# 使用莎士比亚作品作为示例文本
def load_data():
    url = 'https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt'
    try:
        import urllib.request
        with urllib.request.urlopen(url) as f:
            text = f.read().decode('utf-8')
    except:
        # 如果无法下载，使用简单示例文本
        text = """First Citizen: Before we proceed any further, hear me speak.
All: Speak, speak.
First Citizen: You are all resolved rather to die than to famish?
All: Resolved. resolved.
First Citizen: First, you know Caius Marcius is chief enemy to the people.
All: We know't, we know't.
First Citizen: Let us kill him, and we'll have corn at our own price.
All: Let us kill him, let us kill him!"""
    
    # 获取所有唯一字符
    chars = sorted(list(set(text)))
    vocab_size = len(chars)
    
    # 创建字符到索引的映射
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for i, ch in enumerate(chars)}
    
    # 编码函数
    def encode(s): return [stoi[c] for c in s]
    def decode(l): return ''.join([itos[i] for i in l])
    
    # 将整个文本编码为tensor
    data = torch.tensor(encode(text), dtype=torch.long)
    
    # 分割训练集和验证集
    n = int(0.9 * len(data))
    train_data = data[:n]
    val_data = data[n:]
    
    return train_data, val_data, vocab_size, decode

class DataLoader:
    def __init__(self, data, batch_size, block_size):
        self.data = data
        self.batch_size = batch_size
        self.block_size = block_size
        
    def get_batch(self):
        ix = torch.randint(len(self.data) - self.block_size, (self.batch_size,))
        x = torch.stack([self.data[i:i+self.block_size] for i in ix])
        y = torch.stack([self.data[i+1:i+self.block_size+1] for i in ix])
        return x, y

# ========== 模型定义 ==========
class Head(nn.Module):
    """单头注意力机制"""
    def __init__(self, head_size, n_embd, block_size, dropout):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)
        q = self.query(x)
        wei = q @ k.transpose(-2, -1) * C**-0.5
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))
        wei = torch.softmax(wei, dim=-1)
        wei = self.dropout(wei)
        v = self.value(x)
        out = wei @ v
        return out

class MultiHeadAttention(nn.Module):
    """多头注意力"""
    def __init__(self, num_heads, head_size, n_embd, block_size, dropout):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size, n_embd, block_size, dropout) for _ in range(num_heads)])
        self.proj = nn.Linear(n_embd, n_embd)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        out = self.dropout(self.proj(out))
        return out

class FeedForward(nn.Module):
    """前馈网络"""
    def __init__(self, n_embd, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )
        
    def forward(self, x):
        return self.net(x)

class Block(nn.Module):
    """Transformer块"""
    def __init__(self, n_embd, n_head, block_size, dropout):
        super().__init__()
        head_size = n_embd // n_head
        self.sa = MultiHeadAttention(n_head, head_size, n_embd, block_size, dropout)
        self.ffwd = FeedForward(n_embd, dropout)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)
        
    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x

class BigramLanguageModel(nn.Module):
    """简化的GPT模型"""
    def __init__(self, vocab_size, n_embd, n_head, n_layer, block_size, dropout):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*[Block(n_embd, n_head, block_size, dropout) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)
        self.block_size = block_size
        
    def forward(self, idx, targets=None):
        B, T = idx.shape
        tok_emb = self.token_embedding_table(idx)
        pos_emb = self.position_embedding_table(torch.arange(T, device=idx.device))
        x = tok_emb + pos_emb
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)
        
        loss = None
        if targets is not None:
            B, T, C = logits.shape
            logits = logits.view(B*T, C)
            targets = targets.view(B*T)
            loss = torch.nn.functional.cross_entropy(logits, targets)
        return logits, loss
    
    def generate(self, idx, max_new_tokens, temperature=1.0):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.block_size:]
            logits, _ = self.forward(idx_cond)
            logits = logits[:, -1, :] / temperature
            probs = torch.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx

# ========== 训练函数 ==========
def train_model(config, train_data, val_data, vocab_size, decode, model_name="Model"):
    print(f"\n{'='*50}")
    print(f"Training {model_name}")
    print(f"Parameters: batch_size={config['batch_size']}, block_size={config['block_size']}, ")
    print(f"            n_embd={config['n_embd']}, max_iters={config['max_iters']}, ")
    print(f"            learning_rate={config['learning_rate']}")
    print(f"{'='*50}")
    
    # 创建数据加载器
    train_loader = DataLoader(train_data, config['batch_size'], config['block_size'])
    val_loader = DataLoader(val_data, config['batch_size'], config['block_size'])
    
    # 创建模型
    model = BigramLanguageModel(
        vocab_size, config['n_embd'], config['n_head'],
        config['n_layer'], config['block_size'], config['dropout']
    )
    
    # 优化器
    optimizer = optim.AdamW(model.parameters(), lr=config['learning_rate'])
    
    # 训练记录
    train_losses = []
    val_losses = []
    steps = []
    
    # 生成初始文本（训练前）
    print(f"\n{model_name} - BEFORE TRAINING:")
    context = torch.zeros((1, 1), dtype=torch.long)
    generated = model.generate(context, max_new_tokens=500, temperature=1.0)[0].tolist()
    initial_text = decode(generated)
    print(initial_text)
    print("\n" + "-"*50)
    
    # 用于保存最佳loss
    best_val_loss = float('inf')
    
    # 训练循环
    for iter in range(config['max_iters']):
        # 每eval_interval评估一次
        if iter % config['eval_interval'] == 0 or iter == config['max_iters'] - 1:
            # 评估损失
            model.eval()
            with torch.no_grad():
                val_loss = 0
                train_loss = 0
                for _ in range(config['eval_iters']):
                    xb, yb = val_loader.get_batch()
                    _, loss = model(xb, yb)
                    val_loss += loss.item()
                    
                    xb_train, yb_train = train_loader.get_batch()
                    _, loss_train = model(xb_train, yb_train)
                    train_loss += loss_train.item()
                
                val_loss /= config['eval_iters']
                train_loss /= config['eval_iters']
                
                train_losses.append(train_loss)
                val_losses.append(val_loss)
                steps.append(iter)
                
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    torch.save(model.state_dict(), f'{model_name.lower().replace(" ", "_")}_best.pth')
                
                print(f"Step {iter:4d}: train_loss = {train_loss:.4f}, val_loss = {val_loss:.4f}")
        
        # 训练步骤
        model.train()
        xb, yb = train_loader.get_batch()
        logits, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    
    # 生成最终文本（训练后）
    print(f"\n{model_name} - AFTER TRAINING:")
    model.eval()
    context = torch.zeros((1, 1), dtype=torch.long)
    generated = model.generate(context, max_new_tokens=500, temperature=0.8)[0].tolist()
    final_text = decode(generated)
    print(final_text)
    print("\n" + "="*50)
    
    return train_losses, val_losses, steps, initial_text, final_text

# ========== 可视化函数 ==========
def plot_losses(losses_dict):
    plt.figure(figsize=(12, 5))
    
    for name, (train_losses, val_losses, steps) in losses_dict.items():
        plt.subplot(1, 2, 1)
        plt.plot(steps, train_losses, label=f'{name} (train)', marker='o', markersize=3)
        plt.xlabel('Steps')
        plt.ylabel('Loss')
        plt.title('Training Loss')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.subplot(1, 2, 2)
        plt.plot(steps, val_losses, label=f'{name} (val)', marker='s', markersize=3)
        plt.xlabel('Steps')
        plt.ylabel('Loss')
        plt.title('Validation Loss')
        plt.legend()
        plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('loss_comparison.png', dpi=150)
    plt.show()

# ========== 主函数 ==========
def main():
    print("Loading data...")
    train_data, val_data, vocab_size, decode = load_data()
    print(f"Vocabulary size: {vocab_size}")
    print(f"Train data size: {len(train_data)}")
    print(f"Val data size: {len(val_data)}")
    
    # 训练原始模型
    train_losses_orig, val_losses_orig, steps_orig, initial_text_orig, final_text_orig = train_model(
        original_config, train_data, val_data, vocab_size, decode, "Original Model"
    )
    
    # 训练修改后的模型
    train_losses_mod, val_losses_mod, steps_mod, initial_text_mod, final_text_mod = train_model(
        modified_config, train_data, val_data, vocab_size, decode, "Modified Model (batch_size=128, lr=1e-3)"
    )
    
    # 绘制损失对比图
    losses_dict = {
        "Original": (train_losses_orig, val_losses_orig, steps_orig),
        "Modified": (train_losses_mod, val_losses_mod, steps_mod)
    }
    plot_losses(losses_dict)
    
    # 保存结果到文件
    with open('training_results.txt', 'w', encoding='utf-8') as f:
        f.write("="*80 + "\n")
        f.write("TRAINING RESULTS\n")
        f.write("="*80 + "\n\n")
        
        f.write("ORIGINAL MODEL CONFIG:\n")
        for k, v in original_config.items():
            f.write(f"  {k}: {v}\n")
        
        f.write("\nMODIFIED MODEL CONFIG:\n")
        for k, v in modified_config.items():
            f.write(f"  {k}: {v}\n")
        
        f.write("\n" + "="*80 + "\n")
        f.write("TEXT GENERATION COMPARISON\n")
        f.write("="*80 + "\n\n")
        
        f.write("ORIGINAL MODEL - BEFORE TRAINING:\n")
        f.write(initial_text_orig + "\n\n")
        
        f.write("ORIGINAL MODEL - AFTER TRAINING:\n")
        f.write(final_text_orig + "\n\n")
        
        f.write("MODIFIED MODEL - BEFORE TRAINING:\n")
        f.write(initial_text_mod + "\n\n")
        
        f.write("MODIFIED MODEL - AFTER TRAINING:\n")
        f.write(final_text_mod + "\n\n")
        
        f.write("="*80 + "\n")
        f.write(f"Final losses:\n")
        f.write(f"Original Model - Final Train Loss: {train_losses_orig[-1]:.4f}, Final Val Loss: {val_losses_orig[-1]:.4f}\n")
        f.write(f"Modified Model - Final Train Loss: {train_losses_mod[-1]:.4f}, Final Val Loss: {val_losses_mod[-1]:.4f}\n")
    
    print("\n" + "="*50)
    print("Training completed! Results saved to:")
    print("  - loss_comparison.png (loss plot)")
    print("  - training_results.txt (detailed results)")
    print("  - *_best.pth (model checkpoints)")
    print("="*50)

if __name__ == "__main__":
    main()