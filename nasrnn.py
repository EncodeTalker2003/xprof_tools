import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchax
import jax
import jax.numpy as jnp
from tqdm import tqdm

class NASRNNCell(nn.Module):
    def __init__(self, hidden_size):
        super(NASRNNCell, self).__init__()
        self.hidden_size = hidden_size
        
        # 对应 Rust 代码中 8 次循环生成的 8 组独立权重 (w1, w2)
        # 将其堆叠在一起以便使用 einsum 进行并行矩阵计算
        self.W_x = nn.Parameter(torch.randn([ 8, hidden_size, hidden_size ]) / hidden_size)
        self.W_h = nn.Parameter(torch.randn([ 8, hidden_size, hidden_size ]) / hidden_size)

    def forward(self, x, h):
        # x_proj & h_proj 形状: [ batch_size, 8, hidden_size ]
        # 一次性计算出 tmp 到 tmp 的所有投影映射
        x_proj = torch.einsum('bd,ndh->bnh', x, self.W_x)
        h_proj = torch.einsum('bd,ndh->bnh', h, self.W_h)
        tmp = x_proj + h_proj
        
        # 提取各个临时变量 (对应 Rust 里的 tmp..tmp)
        # 遵循要求的空格括号格式
        tmp_0 = tmp[ :, 0 ]
        tmp_1 = tmp[ :, 1 ]
        tmp_2 = tmp[ :, 2 ]
        tmp_3 = tmp[ :, 3 ]
        tmp_4 = tmp[ :, 4 ]
        tmp_5 = tmp[ :, 5 ]
        tmp_6 = tmp[ :, 6 ]
        tmp_7 = tmp[ :, 7 ]
        
        # NAS RNN 计算图拓扑构建 (对应 Rust 代码里的 midt)
        midt_0 = F.relu(tmp_0) + torch.sigmoid(tmp_3)
        midt_1 = torch.sigmoid(tmp_1) + torch.tanh(tmp_2)
        midt_2 = torch.sigmoid(tmp_4) * torch.tanh(tmp_5)
        midt_3 = torch.sigmoid(tmp_6) * F.relu(tmp_7)
        
        midt_4 = torch.sigmoid(midt_1) + torch.tanh(midt_2)
        midt_5 = torch.tanh(midt_0) * torch.tanh(midt_3)
        midt_6 = torch.tanh(midt_4) * torch.tanh(midt_5)
        
        return torch.tanh(midt_6)

class NASRNN(nn.Module):
    def __init__(self, hidden_size, length):
        super(NASRNN, self).__init__()
        self.hidden_size = hidden_size
        self.length = length
        self.cell = NASRNNCell(hidden_size)

    def forward(self, xs, state=None):
        # xs: [ batch_size, length, hidden_size ]
        batch_size = xs.size(0)
        if state is None:
            state = torch.zeros([ batch_size, self.hidden_size ], device=xs.device)
            
        outputs = [ ]
        # 沿时间步展开 (对应 Rust 源码中 step 2 的循环)
        for i in range(self.length):
            x = xs[ :, i ]
            state = self.cell(x, state)
            outputs.append(state)
            
        # 在第 1 维度上拼接起来
        return torch.stack(outputs, dim=1)

# 超参对齐
LENGTH = 64
HIDDEN_SIZE = 2048
BATCH_SIZE = 16  # 对应 Rust 中 input size 为 [1, HIDDEN_SIZE]

def benchmark():
    print("Initializing NASRNN Model...")
    # 实例化模型
    model = NASRNN(HIDDEN_SIZE, LENGTH)

    # 在加载/验证基本模型完成之后，开启 torchax
    print("Enabling torchax globally...")
    torchax.enable_globally()
    
    model = model.to('jax')
    print("Extracting JAX weights and function...")
    weights, func = torchax.extract_jax(model)
    
    # 初始化 JAX 随机数据
    key = jax.random.PRNGKey(42)
    # 确保括号内保留空格的特定格式要求
    x_jax = jax.random.normal(key, [ BATCH_SIZE, LENGTH, HIDDEN_SIZE ])
    
    # 封装 XLA 推理闭包
    @jax.jit
    def inference_step(w, x_in):
        return func(w, ( x_in, ))

    # ==========================================
    # 预热与 XLA 编译 (Warmup)
    # ==========================================
    print("Compiling XLA graphs (Warmup)...")
    start_compile = time.time()
    out = inference_step(weights, x_jax)
    jax.block_until_ready(out)
    compile_time = time.time() - start_compile
    print(f"Warmup & Compilation complete in {compile_time:.2f} seconds.")

    # ==========================================
    # 性能压测 (Benchmark)
    # ==========================================
    n_iters = 50

    start_time = time.time()
    for _ in tqdm(range(n_iters), desc="Inference"):
        out = inference_step(weights, x_jax)
    
    # 等待异步队列完成
    jax.block_until_ready(out) 
    
    infer_time = (time.time() - start_time) / n_iters
    print(f"平均 XLA 推理耗时 (每步): {infer_time * 1000:.2f} ms")


if __name__ == "__main__":
    benchmark()