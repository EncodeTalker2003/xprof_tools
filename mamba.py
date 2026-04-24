import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
import torchax
import jax
import jax.numpy as jnp

# 引入复用的 profiling 工具函数
from xprof_utils import profile_compiled_function

# 1. 全局启用 torchax
torchax.enable_globally()

class Model(nn.Module):
    def __init__(self, batch_size, seq_length, n_heads, d_head, d_state, block_len=64):
        """
        Mamba Structured State Space model implementation for benchmarking.
        """
        super(Model, self).__init__()
        
        assert seq_length % block_len == 0, "Sequence length must be divisible by block length"
        
        self.batch_size = batch_size
        self.seq_length = seq_length
        self.n_heads = n_heads
        self.d_head = d_head
        self.d_state = d_state
        self.block_len = block_len
        
        # Initialize parameters
        self.A = nn.Parameter(torch.randn(batch_size, seq_length, n_heads))
        self.B = nn.Parameter(torch.randn(batch_size, seq_length, n_heads, d_state))
        self.C = nn.Parameter(torch.randn(batch_size, seq_length, n_heads, d_state))
        
    def segsum(self, x):
        """Naive segment sum calculation."""
        T = x.size(-1)
        x_cumsum = torch.cumsum(x, dim=-1)
        # 严格遵守括号内加空格的规范
        x_segsum = x_cumsum[ ..., :, None ] - x_cumsum[ ..., None, : ]
        mask = torch.tril(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=0)
        # 【微调防报错】: 使用原生的 -float('inf') 替代 -torch.inf 以更好适配 JAX tracing
        x_segsum = x_segsum.masked_fill(~mask, -float('inf'))
        return x_segsum
    
    def forward(self, X, initial_states=None):
        """
        Forward pass implementing the SSD operation.
        """
        # Rearrange into blocks/chunks
        X_blocks, A_blocks, B_blocks, C_blocks = [
            rearrange(x, "b (c l) ... -> b c l ...", l=self.block_len)
            for x in (X, self.A, self.B, self.C)
        ]
        
        A_blocks = rearrange(A_blocks, "b c l h -> b h c l")
        A_cumsum = torch.cumsum(A_blocks, dim=-1)
        
        # 1. Compute diagonal block outputs
        L = torch.exp(self.segsum(A_blocks))
        Y_diag = torch.einsum("bclhn,bcshn,bhcls,bcshp->bclhp", 
                             C_blocks, B_blocks, L, X_blocks)
        
        # 2. Compute intra-chunk states
        decay_states = torch.exp((A_cumsum[ :, :, :, -1: ] - A_cumsum))
        states = torch.einsum("bclhn,bhcl,bclhp->bchpn", 
                            B_blocks, decay_states, X_blocks)
        
        # 3. Compute inter-chunk recurrence
        if initial_states is None:
            initial_states = torch.zeros_like(states[ :, :1 ])
        states = torch.cat([ initial_states, states ], dim=1)
        
        decay_chunk = torch.exp(self.segsum(F.pad(A_cumsum[ :, :, :, -1 ], (1, 0))))
        new_states = torch.einsum("bhzc,bchpn->bzhpn", decay_chunk, states)
        return new_states[ :, -1 ]

# ==========================================
# JAX / XLA 压测工作流
# ==========================================
# 保持你原始的超大尺寸参数配置
batch_size = 2048
seq_length = 128
n_heads = 8
d_head = 64
d_state = 16
block_len = 64

def benchmark():
    print(f"Initializing Model with Batch={batch_size}, Seq={seq_length}...")
    # 实例化模型并转移至 JAX 后端
    model = Model(batch_size, seq_length, n_heads, d_head, d_state, block_len).to('jax')
    model.eval()

    # 提取权重与前向传播纯函数
    print("Extracting JAX weights and function...")
    weights, func = torchax.extract_jax(model)

    # 防御性转换：确保可能存在的整形或布尔值转换为 float32 兼容梯度计算
    weights = jax.tree_util.tree_map(
        lambda x: x.astype(jnp.float32) if jnp.issubdtype(x.dtype, jnp.integer) or jnp.issubdtype(x.dtype, jnp.bool_) else x, 
        weights
    )

    # 3. 初始化 JAX 随机数据
    key = jax.random.PRNGKey(42)
    # 构造输入张量 (已剥离目标张量 target)
    x = jax.random.normal(key, (batch_size, seq_length, n_heads, d_head))

    # ==========================================
    # 定义推理函数（待编译）
    # ==========================================
    def inference_step(w, x_in):
        return func(w, (x_in,))

    # ==========================================
    # 显式 AOT 编译
    # ==========================================
    print("Compiling XLA graphs... This may take a while for large batch sizes.")
    start_compile = time.time()
    compiled_inference = jax.jit(inference_step).lower(weights, x).compile()
    compile_time = time.time() - start_compile
    print(f"Compilation complete in {compile_time:.2f} seconds.")

    # ==========================================
    # 预热 (Warmup)
    # ==========================================
    # 警告：由于 batch_size=2048 和重度 einsum，这一步可能会在显存较小的卡上 OOM
    print("Warming up for inference...")
    for _ in range(5):
        out = compiled_inference(weights, x)
    jax.block_until_ready(out)
    print("Warmup complete.")

    # ==========================================
    # 性能压测 (Benchmark)
    # ==========================================
    n_iters = 50
    print("Starting XLA Profiling...")

    profile_result = profile_compiled_function(
        compiled_fn=compiled_inference,
        args=(weights, x),
        nrepeat=n_iters
    )

    print("\n--- Profiling Summary ---")
    print(f"迭代次数 (Steps)         : {profile_result[ 'nrepeat' ]}")
    print(f"最佳 XLA 推理耗时 (Min)  : {profile_result[ 'min_time_ms' ]:.4f} ms")
    print(f"平均 XLA 推理耗时 (Avg)  : {profile_result[ 'avg_time_ms' ]:.4f} ms")
    print(f"推理耗时标准差 (Std)     : {profile_result[ 'std_time_ms' ]:.4f} ms")
    
    if "trace_dir" in profile_result:
        print(f"Profile Traces 保存路径  : {profile_result[ 'trace_dir' ]}")

if __name__ == "__main__":
    benchmark()