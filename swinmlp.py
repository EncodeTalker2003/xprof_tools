# --------------------------------------------------------
# Swin Transformer
# Copyright (c) 2021 Microsoft
# Licensed under The MIT License [see LICENSE for details]
# Written by Ze Liu
# --------------------------------------------------------

import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from itertools import repeat
import collections.abc
import torch.utils.checkpoint as checkpoint

# 引入 torchax 和 jax 测试相关的库
import torchax
import jax
import jax.numpy as jnp

# 引入复用的 profiling 工具函数
from xprof_utils import profile_compiled_function

# 1. 全局启用 torchax，劫持并重定向 PyTorch 的算子操作
torchax.enable_globally()

class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x

def window_partition(x, window_size):
    B, H, W, C = x.shape
    x = x.view(B, H // window_size, window_size, W // window_size, window_size, C)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, C)
    return windows

def window_reverse(windows, window_size, H, W):
    B = int(windows.shape[ 0 ] / (H * W / window_size / window_size))
    x = windows.view(B, H // window_size, W // window_size, window_size, window_size, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)
    return x

class SwinMLPBlock(nn.Module):
    def __init__(self, dim, input_resolution, num_heads, window_size=7, shift_size=0,
                 mlp_ratio=4., drop=0., drop_path=0.,
                 act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        self.mlp_ratio = mlp_ratio
        if min(self.input_resolution) <= self.window_size:
            self.shift_size = 0
            self.window_size = min(self.input_resolution)
        assert 0 <= self.shift_size < self.window_size, "shift_size must in 0-window_size"

        self.padding = [ self.window_size - self.shift_size, self.shift_size,
                         self.window_size - self.shift_size, self.shift_size ]

        self.norm1 = norm_layer(dim)
        self.spatial_mlp = nn.Conv1d(self.num_heads * self.window_size ** 2,
                                     self.num_heads * self.window_size ** 2,
                                     kernel_size=1,
                                     groups=self.num_heads)

        self.drop_path = nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

    def forward(self, x):
        H, W = self.input_resolution
        B, L, C = x.shape

        shortcut = x
        x = self.norm1(x)
        x = x.view(B, H, W, C)

        if self.shift_size > 0:
            P_l, P_r, P_t, P_b = self.padding
            shifted_x = F.pad(x, [ 0, 0, P_l, P_r, P_t, P_b ], "constant", 0)
        else:
            shifted_x = x
        _, _H, _W, _ = shifted_x.shape

        x_windows = window_partition(shifted_x, self.window_size)
        x_windows = x_windows.view(-1, self.window_size * self.window_size, C)

        x_windows_heads = x_windows.view(-1, self.window_size * self.window_size, self.num_heads, C // self.num_heads)
        x_windows_heads = x_windows_heads.transpose(1, 2)
        x_windows_heads = x_windows_heads.reshape(-1, self.num_heads * self.window_size * self.window_size,
                                                  C // self.num_heads)
        spatial_mlp_windows = self.spatial_mlp(x_windows_heads)
        spatial_mlp_windows = spatial_mlp_windows.view(-1, self.num_heads, self.window_size * self.window_size,
                                                       C // self.num_heads).transpose(1, 2)
        spatial_mlp_windows = spatial_mlp_windows.reshape(-1, self.window_size * self.window_size, C)

        spatial_mlp_windows = spatial_mlp_windows.reshape(-1, self.window_size, self.window_size, C)
        shifted_x = window_reverse(spatial_mlp_windows, self.window_size, _H, _W)

        if self.shift_size > 0:
            P_l, P_r, P_t, P_b = self.padding
            x = shifted_x[ :, P_t:-P_b, P_l:-P_r, : ].contiguous()
        else:
            x = shifted_x
        x = x.view(B, H * W, C)

        x = shortcut + self.drop_path(x)
        x = x + self.drop_path(self.mlp(self.norm2(x)))

        return x

class PatchMerging(nn.Module):
    def __init__(self, input_resolution, dim, norm_layer=nn.LayerNorm):
        super().__init__()
        self.input_resolution = input_resolution
        self.dim = dim
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)
        self.norm = norm_layer(4 * dim)

    def forward(self, x):
        H, W = self.input_resolution
        B, L, C = x.shape

        x = x.view(B, H, W, C)

        x0 = x[ :, 0::2, 0::2, : ]
        x1 = x[ :, 1::2, 0::2, : ]
        x2 = x[ :, 0::2, 1::2, : ]
        x3 = x[ :, 1::2, 1::2, : ]
        x = torch.cat([ x0, x1, x2, x3 ], -1)
        x = x.view(B, -1, 4 * C)

        x = self.norm(x)
        x = self.reduction(x)

        return x

class BasicLayer(nn.Module):
    def __init__(self, dim, input_resolution, depth, num_heads, window_size,
                 mlp_ratio=4., drop=0., drop_path=0.,
                 norm_layer=nn.LayerNorm, downsample=None, use_checkpoint=False):

        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.depth = depth
        self.use_checkpoint = use_checkpoint

        self.blocks = nn.ModuleList([
            SwinMLPBlock(dim=dim, input_resolution=input_resolution,
                         num_heads=num_heads, window_size=window_size,
                         shift_size=0 if (i % 2 == 0) else window_size // 2,
                         mlp_ratio=mlp_ratio,
                         drop=drop,
                         drop_path=drop_path[ i ] if isinstance(drop_path, list) else drop_path,
                         norm_layer=norm_layer)
            for i in range(depth)
        ])

        if downsample is not None:
            self.downsample = downsample(input_resolution, dim=dim, norm_layer=norm_layer)
        else:
            self.downsample = None

    def forward(self, x):
        for blk in self.blocks:
            if self.use_checkpoint:
                x = checkpoint.checkpoint(blk, x)
            else:
                x = blk(x)
        if self.downsample is not None:
            x = self.downsample(x)
        return x

def _ntuple(n):
    def parse(x):
        if isinstance(x, collections.abc.Iterable) and not isinstance(x, str):
            return tuple(x)
        return tuple(repeat(x, n))
    return parse
to_2tuple = _ntuple(2)

class PatchEmbed(nn.Module):
    def __init__(self, img_size=224, patch_size=4, in_chans=3, embed_dim=96, norm_layer=None):
        super().__init__()
        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)
        patches_resolution = [ img_size[ 0 ] // patch_size[ 0 ], img_size[ 1 ] // patch_size[ 1 ] ]
        self.img_size = img_size
        self.patch_size = patch_size
        self.patches_resolution = patches_resolution
        self.num_patches = patches_resolution[ 0 ] * patches_resolution[ 1 ]

        self.in_chans = in_chans
        self.embed_dim = embed_dim

        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        if norm_layer is not None:
            self.norm = norm_layer(embed_dim)
        else:
            self.norm = None

    def forward(self, x):
        B, C, H, W = x.shape
        x = self.proj(x).flatten(2).transpose(1, 2)
        if self.norm is not None:
            x = self.norm(x)
        return x

class Model(nn.Module):
    def __init__(self, img_size=224, patch_size=4, in_chans=3, num_classes=1000,
                 embed_dim=96, depths=[ 2, 2, 6, 2 ], num_heads=[ 3, 6, 12, 24 ],
                 window_size=7, mlp_ratio=4., drop_rate=0., drop_path_rate=0.1,
                 norm_layer=nn.LayerNorm, patch_norm=True,
                 use_checkpoint=False, **kwargs):
        super().__init__()

        self.num_classes = num_classes
        self.num_layers = len(depths)
        self.embed_dim = embed_dim
        self.patch_norm = patch_norm
        self.num_features = int(embed_dim * 2 ** (self.num_layers - 1))
        self.mlp_ratio = mlp_ratio

        self.patch_embed = PatchEmbed(
            img_size=img_size, patch_size=patch_size, in_chans=in_chans, embed_dim=embed_dim,
            norm_layer=norm_layer if self.patch_norm else None)
        patches_resolution = self.patch_embed.patches_resolution

        self.pos_drop = nn.Dropout(p=drop_rate)
        dpr = [ x.item() for x in torch.linspace(0, drop_path_rate, sum(depths)) ]

        self.layers = nn.ModuleList()
        for i_layer in range(self.num_layers):
            layer = BasicLayer(dim=int(embed_dim * 2 ** i_layer),
                               input_resolution=(patches_resolution[ 0 ] // (2 ** i_layer),
                                                 patches_resolution[ 1 ] // (2 ** i_layer)),
                               depth=depths[ i_layer ],
                               num_heads=num_heads[ i_layer ],
                               window_size=window_size,
                               mlp_ratio=self.mlp_ratio,
                               drop=drop_rate,
                               drop_path=dpr[ sum(depths[ :i_layer ]) : sum(depths[ :i_layer + 1 ]) ],
                               norm_layer=norm_layer,
                               downsample=PatchMerging if (i_layer < self.num_layers - 1) else None,
                               use_checkpoint=use_checkpoint)
            self.layers.append(layer)

        self.norm = norm_layer(self.num_features)
        self.avgpool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Linear(self.num_features, num_classes) if num_classes > 0 else nn.Identity()

    def forward_features(self, x):
        x = self.patch_embed(x)
        x = self.pos_drop(x)
        for layer in self.layers:
            x = layer(x)
        x = self.norm(x)
        x = self.avgpool(x.transpose(1, 2))
        x = torch.flatten(x, 1)
        return x

    def forward(self, x):
        x = self.forward_features(x)
        x = self.head(x)
        return x

# ==========================================
# 业务逻辑：模型定义与评测
# ==========================================
batch_size = 10
image_size = 224
num_classes = 1000

def get_init_inputs():
    return [ ]

def benchmark():
    print("Initializing SwinMLP Model...")
    # 2. 实例化 PyTorch 模型，并将其参数转移到 'jax' 设备后端
    model = Model(*get_init_inputs())
    model.eval()
    
    print("Enabling torchax globally...")
    torchax.enable_globally()
    
    model = model.to('jax')

    # 提取纯函数 (func) 以及作为 JAX PyTree 的权重字典 (weights)
    print("Extracting JAX weights and function...")
    weights, func = torchax.extract_jax(model)

    # 3. 使用 JAX 原生的随机数组生成图像数据
    key = jax.random.PRNGKey(42)
    # 构建适合 CV 模型的图像输入格式：(B, C, H, W)
    x = jax.random.normal(key, (batch_size, 3, image_size, image_size))

    # ==========================================
    # 定义推理函数（待编译）
    # ==========================================
    def inference_step(w, x_in):
        # func 的调用约定: func(weights, args_tuple, kwargs_dict)
        return func(w, (x_in,))

    # ==========================================
    # 显式 AOT 编译
    # ==========================================
    print("Compiling XLA graphs...")
    start_compile = time.time()
    compiled_inference = jax.jit(inference_step).lower(weights, x).compile()
    compile_time = time.time() - start_compile
    print(f"Compilation complete in {compile_time:.2f} seconds.")

    # ==========================================
    # 预热 (Warmup)
    # ==========================================
    print("Warming up for inference...")
    for _ in range(5):
        out = compiled_inference(weights, x)
    jax.block_until_ready(out)
    print("Warmup complete.")

    # ==========================================
    # 性能压测 (Benchmark)
    # ==========================================
    # Swin 模型相对较重，测 20 次即可获取稳定的性能数据
    n_iters = 20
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