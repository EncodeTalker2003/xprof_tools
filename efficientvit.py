import torch
import torchax
import jax
import timm

# 引入复用的 profiling 工具函数
from xprof_utils import profile_compiled_function

class Model(torch.nn.Module):
    def __init__(self, model_name):
        super().__init__()
        self.model_name = model_name
        self.model = timm.create_model(self.model_name, pretrained=True)

    def forward(self, x):
        return self.model(x)

def benchmark():
    model_name = "efficientvit_b2.r224_in1k"
    batch_size = 16
    image_size = 224
    channels = 3

    print(f"Initializing Model {model_name}...")
    model = Model(model_name)
    model.eval()

    print("Enabling torchax globally...")
    torchax.enable_globally()

    model = model.to('jax')

    print("Extracting JAX weights and function...")
    weights, func = torchax.extract_jax(model)

    key = jax.random.PRNGKey(42)
    x_jax = jax.random.normal(key, shape=(batch_size, channels, image_size, image_size))

    # 定义推理函数（尚未编译）
    def inference_step(w, x_in):
        return func(w, (x_in,))

    # 1. 显式进行 AOT 编译
    print("Compiling XLA graphs...")
    compiled_inference = jax.jit(inference_step).lower(weights, x_jax).compile()

    # 2. 预热 (Warmup)
    print("Warming up...")
    for _ in range(5):
        out = compiled_inference(weights, x_jax)
    jax.block_until_ready(out)
    print("Warmup complete.")

    # 打印前 5 个类别的 logits 以确认输出正常，确保所有的索引符号均留有空格
    sample_logits = out[ 0 ][ :5 ]
    print(f"Sample Logits: {sample_logits}")

    # 3. 性能压测 (Benchmark)
    print("Starting XLA Profiling...")
    n_iters = 50
    
    profile_result = profile_compiled_function(
        compiled_fn=compiled_inference,
        args=(weights, x_jax),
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