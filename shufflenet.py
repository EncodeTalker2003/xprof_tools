import time
import math
from dataclasses import dataclass
from typing import Dict, Any, List

import jax
import jax.numpy as jnp
from jax import lax

from xprof_utils import profile_compiled_function


# ==========================================
# 配置
# ==========================================

batch_size = 1
input_channels = 3
height = 224
width = 224
num_classes = 1000

groups = 3
stages_repeats = [3, 7, 3]
stages_out_channels = [24, 240, 480, 960]


@dataclass(frozen=True)
class ShuffleNetConfig:
    num_classes: int = 1000
    groups: int = 3
    stages_repeats: tuple = (3, 7, 3)
    stages_out_channels: tuple = (24, 240, 480, 960)
    bn_eps: float = 1e-5


# ==========================================
# 基础算子：Conv / BN / ReLU / Pool / Shuffle
# ==========================================

def conv2d_nchw(
    x: jax.Array,
    weight: jax.Array,
    stride: int = 1,
    padding: int = 0,
    groups: int = 1,
) -> jax.Array:
    """
    等价于 PyTorch:

        nn.Conv2d(..., stride=stride, padding=padding, groups=groups, bias=False)

    输入:
        x      : NCHW
        weight : OIHW，其中 I = in_channels // groups
    """

    return lax.conv_general_dilated(
        lhs=x,
        rhs=weight,
        window_strides=(stride, stride),
        padding=((padding, padding), (padding, padding)),
        dimension_numbers=("NCHW", "OIHW", "NCHW"),
        feature_group_count=groups,
    )


def batch_norm_eval_nchw(
    x: jax.Array,
    weight: jax.Array,
    bias: jax.Array,
    running_mean: jax.Array,
    running_var: jax.Array,
    eps: float = 1e-5,
) -> jax.Array:
    """
    等价于 PyTorch eval() 模式下的 nn.BatchNorm2d。

    PyTorch eval 语义:

        y = (x - running_mean) / sqrt(running_var + eps)
        y = y * weight + bias

    其中 weight/bias/running_mean/running_var shape 均为 (C,)。
    """

    mean = running_mean[None, :, None, None]
    var = running_var[None, :, None, None]
    gamma = weight[None, :, None, None]
    beta = bias[None, :, None, None]

    y = (x - mean) * lax.rsqrt(var + eps)
    y = y * gamma + beta

    return y


def relu(x: jax.Array) -> jax.Array:
    return jnp.maximum(x, 0)


def maxpool2d_nchw(
    x: jax.Array,
    kernel_size: int = 3,
    stride: int = 2,
    padding: int = 1,
) -> jax.Array:
    """
    等价于 PyTorch:

        nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

    注意：
    PyTorch MaxPool 的 padding 等价于用 -inf padding，而不是 0 padding。
    """

    x = jnp.pad(
        x,
        pad_width=(
            (0, 0),
            (0, 0),
            (padding, padding),
            (padding, padding),
        ),
        mode="constant",
        constant_values=-jnp.inf,
    )

    return lax.reduce_window(
        operand=x,
        init_value=-jnp.inf,
        computation=lax.max,
        window_dimensions=(1, 1, kernel_size, kernel_size),
        window_strides=(1, 1, stride, stride),
        padding="VALID",
    )


def adaptive_avg_pool2d_1x1_nchw(x: jax.Array) -> jax.Array:
    """
    等价于 PyTorch:

        F.adaptive_avg_pool2d(x, (1, 1))

    对于输出大小为 1x1 的情况，等价于对 H/W 维度取均值。
    """

    return jnp.mean(x, axis=(2, 3), keepdims=True)


def channel_shuffle(x: jax.Array, groups: int) -> jax.Array:
    """
    等价于 PyTorch ChannelShuffle.forward:

        batch_size, channels, height, width = x.size()
        channels_per_group = channels // groups
        x = x.view(batch_size, groups, channels_per_group, height, width)
        x = x.transpose(1, 2).contiguous()
        x = x.view(batch_size, -1, height, width)
    """

    batch_size, channels, h, w = x.shape
    channels_per_group = channels // groups

    x = jnp.reshape(
        x,
        (
            batch_size,
            groups,
            channels_per_group,
            h,
            w,
        ),
    )

    x = jnp.transpose(
        x,
        (
            0,
            2,
            1,
            3,
            4,
        ),
    )

    x = jnp.reshape(
        x,
        (
            batch_size,
            channels,
            h,
            w,
        ),
    )

    return x


# ==========================================
# 参数初始化
# ==========================================

def conv_weight_init(
    key: jax.Array,
    out_channels: int,
    in_channels_per_group: int,
    kernel_size: int,
    dtype=jnp.float32,
) -> jax.Array:
    """
    近似 PyTorch Conv2d 默认初始化。

    PyTorch Conv2d 默认使用 kaiming_uniform_(a=sqrt(5))。
    对 bias=False 的卷积来说，只需要初始化 weight。

    该配置下等价 uniform 范围大致为:

        [-1 / sqrt(fan_in), 1 / sqrt(fan_in)]
    """

    fan_in = in_channels_per_group * kernel_size * kernel_size
    bound = 1.0 / math.sqrt(fan_in)

    return jax.random.uniform(
        key,
        shape=(
            out_channels,
            in_channels_per_group,
            kernel_size,
            kernel_size,
        ),
        minval=-bound,
        maxval=bound,
        dtype=dtype,
    )


def linear_weight_bias_init(
    key_w: jax.Array,
    key_b: jax.Array,
    out_features: int,
    in_features: int,
    dtype=jnp.float32,
):
    """
    近似 PyTorch nn.Linear 默认初始化。

    weight shape:
        PyTorch Linear 为 (out_features, in_features)

    bias:
        uniform(-1/sqrt(fan_in), 1/sqrt(fan_in))
    """

    bound = 1.0 / math.sqrt(in_features)

    weight = jax.random.uniform(
        key_w,
        shape=(out_features, in_features),
        minval=-bound,
        maxval=bound,
        dtype=dtype,
    )

    bias = jax.random.uniform(
        key_b,
        shape=(out_features,),
        minval=-bound,
        maxval=bound,
        dtype=dtype,
    )

    return weight, bias


def bn_params(num_channels: int, dtype=jnp.float32) -> Dict[str, jax.Array]:
    """
    等价于 PyTorch BatchNorm2d 初始化状态。

    eval() 下使用:
        running_mean = 0
        running_var  = 1
        weight       = 1
        bias         = 0
    """

    return {
        "weight": jnp.ones((num_channels,), dtype=dtype),
        "bias": jnp.zeros((num_channels,), dtype=dtype),
        "running_mean": jnp.zeros((num_channels,), dtype=dtype),
        "running_var": jnp.ones((num_channels,), dtype=dtype),
    }


# ==========================================
# ShuffleNet 纯 JAX 模型
# ==========================================

class ShuffleNetJAX:
    def __init__(self, config: ShuffleNetConfig):
        self.config = config

    def init_params(self, key: jax.Array) -> Dict[str, Any]:
        cfg = self.config

        params: Dict[str, Any] = {}

        key_iter = iter(jax.random.split(key, 256))

        # conv1: Conv2d(3, 24, kernel_size=3, stride=2, padding=1, bias=False)
        params["conv1"] = {
            "weight": conv_weight_init(
                next(key_iter),
                out_channels=3 if False else cfg.stages_out_channels[0],
                in_channels_per_group=3,
                kernel_size=3,
            )
        }

        params["bn1"] = bn_params(cfg.stages_out_channels[0])

        # stage2 / stage3 / stage4
        params["stages"] = []

        in_channels = cfg.stages_out_channels[0]

        for stage_idx, repeats in enumerate(cfg.stages_repeats):
            out_channels = cfg.stages_out_channels[stage_idx + 1]
            stage_params = []

            for unit_idx in range(repeats):
                unit_in_channels = in_channels if unit_idx == 0 else out_channels
                unit_params = self.init_unit_params(
                    key_iter,
                    in_channels=unit_in_channels,
                    out_channels=out_channels,
                    groups=cfg.groups,
                )
                stage_params.append(unit_params)

            params["stages"].append(stage_params)
            in_channels = out_channels

        # conv5: Conv2d(960, 1024, kernel_size=1, stride=1, padding=0, bias=False)
        params["conv5"] = {
            "weight": conv_weight_init(
                next(key_iter),
                out_channels=1024,
                in_channels_per_group=cfg.stages_out_channels[-1],
                kernel_size=1,
            )
        }

        params["bn5"] = bn_params(1024)

        # fc: Linear(1024, num_classes)
        fc_w, fc_b = linear_weight_bias_init(
            next(key_iter),
            next(key_iter),
            out_features=cfg.num_classes,
            in_features=1024,
        )

        params["fc"] = {
            "weight": fc_w,
            "bias": fc_b,
        }

        return params

    def init_unit_params(
        self,
        key_iter,
        in_channels: int,
        out_channels: int,
        groups: int,
    ) -> Dict[str, Any]:
        """
        等价于 ShuffleNetUnit.__init__。
        """

        assert out_channels % 4 == 0

        mid_channels = out_channels // 4

        unit = {}

        # conv1:
        # Conv2d(in_channels, mid_channels, kernel_size=1, groups=groups, bias=False)
        unit["conv1"] = {
            "weight": conv_weight_init(
                next(key_iter),
                out_channels=mid_channels,
                in_channels_per_group=in_channels // groups,
                kernel_size=1,
            )
        }
        unit["bn1"] = bn_params(mid_channels)

        # conv2:
        # depthwise Conv2d(mid_channels, mid_channels, kernel_size=3, padding=1,
        #                  groups=mid_channels, bias=False)
        unit["conv2"] = {
            "weight": conv_weight_init(
                next(key_iter),
                out_channels=mid_channels,
                in_channels_per_group=1,
                kernel_size=3,
            )
        }
        unit["bn2"] = bn_params(mid_channels)

        # conv3:
        # Conv2d(mid_channels, out_channels, kernel_size=1, groups=groups, bias=False)
        unit["conv3"] = {
            "weight": conv_weight_init(
                next(key_iter),
                out_channels=out_channels,
                in_channels_per_group=mid_channels // groups,
                kernel_size=1,
            )
        }
        unit["bn3"] = bn_params(out_channels)

        # shortcut:
        # if in_channels == out_channels:
        #     identity
        # else:
        #     Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        #     BatchNorm2d(out_channels)
        if in_channels == out_channels:
            unit["shortcut"] = None
        else:
            unit["shortcut"] = {
                "conv": {
                    "weight": conv_weight_init(
                        next(key_iter),
                        out_channels=out_channels,
                        in_channels_per_group=in_channels,
                        kernel_size=1,
                    )
                },
                "bn": bn_params(out_channels),
            }

        return unit

    def bn_forward(self, x: jax.Array, bn: Dict[str, jax.Array]) -> jax.Array:
        return batch_norm_eval_nchw(
            x,
            bn["weight"],
            bn["bias"],
            bn["running_mean"],
            bn["running_var"],
            eps=self.config.bn_eps,
        )

    def unit_forward(
        self,
        unit: Dict[str, Any],
        x: jax.Array,
        in_channels: int,
        out_channels: int,
    ) -> jax.Array:
        """
        等价于 ShuffleNetUnit.forward。
        """

        cfg = self.config

        mid_channels = out_channels // 4

        # out = F.relu(self.bn1(self.conv1(x)))
        out = conv2d_nchw(
            x,
            unit["conv1"]["weight"],
            stride=1,
            padding=0,
            groups=cfg.groups,
        )
        out = self.bn_forward(out, unit["bn1"])
        out = relu(out)

        # out = self.bn2(self.conv2(out))
        out = conv2d_nchw(
            out,
            unit["conv2"]["weight"],
            stride=1,
            padding=1,
            groups=mid_channels,
        )
        out = self.bn_forward(out, unit["bn2"])

        # out = self.shuffle(out)
        out = channel_shuffle(out, cfg.groups)

        # out = F.relu(self.bn3(self.conv3(out)))
        out = conv2d_nchw(
            out,
            unit["conv3"]["weight"],
            stride=1,
            padding=0,
            groups=cfg.groups,
        )
        out = self.bn_forward(out, unit["bn3"])
        out = relu(out)

        # out += self.shortcut(x)
        if unit["shortcut"] is None:
            shortcut = x
        else:
            shortcut = conv2d_nchw(
                x,
                unit["shortcut"]["conv"]["weight"],
                stride=1,
                padding=0,
                groups=1,
            )
            shortcut = self.bn_forward(
                shortcut,
                unit["shortcut"]["bn"],
            )

        out = out + shortcut

        return out

    def forward(
        self,
        params: Dict[str, Any],
        x: jax.Array,
    ) -> jax.Array:
        """
        等价于 Model.forward。

        输入:
            x shape = (batch_size, 3, 224, 224)

        输出:
            x shape = (batch_size, num_classes)
        """

        cfg = self.config

        # x = F.relu(self.bn1(self.conv1(x)))
        x = conv2d_nchw(
            x,
            params["conv1"]["weight"],
            stride=2,
            padding=1,
            groups=1,
        )
        x = self.bn_forward(x, params["bn1"])
        x = relu(x)

        # x = self.maxpool(x)
        x = maxpool2d_nchw(
            x,
            kernel_size=3,
            stride=2,
            padding=1,
        )

        # stage2 / stage3 / stage4
        in_channels = cfg.stages_out_channels[0]

        for stage_idx, repeats in enumerate(cfg.stages_repeats):
            out_channels = cfg.stages_out_channels[stage_idx + 1]

            for unit_idx in range(repeats):
                unit_in_channels = in_channels if unit_idx == 0 else out_channels

                x = self.unit_forward(
                    params["stages"][stage_idx][unit_idx],
                    x,
                    in_channels=unit_in_channels,
                    out_channels=out_channels,
                )

            in_channels = out_channels

        # x = F.relu(self.bn5(self.conv5(x)))
        x = conv2d_nchw(
            x,
            params["conv5"]["weight"],
            stride=1,
            padding=0,
            groups=1,
        )
        x = self.bn_forward(x, params["bn5"])
        x = relu(x)

        # x = F.adaptive_avg_pool2d(x, (1, 1))
        x = adaptive_avg_pool2d_1x1_nchw(x)

        # x = x.view(x.size(0), -1)
        x = jnp.reshape(
            x,
            (
                x.shape[0],
                -1,
            ),
        )

        # x = self.fc(x)
        #
        # PyTorch Linear:
        #   y = x @ weight.T + bias
        x = jnp.matmul(
            x,
            params["fc"]["weight"].T,
        ) + params["fc"]["bias"]

        return x


# ==========================================
# Benchmark
# ==========================================

def benchmark():
    print("Initializing pure JAX ShuffleNet Model...")

    config = ShuffleNetConfig(
        num_classes=num_classes,
        groups=groups,
        stages_repeats=tuple(stages_repeats),
        stages_out_channels=tuple(stages_out_channels),
    )

    model = ShuffleNetJAX(config)

    print("Initializing JAX parameters and input...")

    key = jax.random.PRNGKey(42)
    key_params, key_x = jax.random.split(key, 2)

    params = model.init_params(key_params)

    # 原代码实际 benchmark 中使用的是 jax.random.normal
    x_jax = jax.random.normal(
        key_x,
        shape=(
            batch_size,
            input_channels,
            height,
            width,
        ),
        dtype=jnp.float32,
    )

    def inference_step(w, x_in):
        return model.forward(w, x_in)

    # ==========================================
    # 显式 AOT 编译
    # ==========================================

    print("Compiling XLA graph...")

    start_compile = time.time()

    compiled_inference = (
        jax.jit(inference_step)
        .lower(params, x_jax)
        .compile()
    )

    compile_time = time.time() - start_compile

    print(f"Compilation complete in {compile_time:.2f} seconds.")

    # ==========================================
    # Warmup
    # ==========================================

    print("Warming up for inference...")

    for _ in range(16):
        out = compiled_inference(params, x_jax)

    jax.block_until_ready(out)

    print("Warmup complete.")

    # ==========================================
    # Profiling
    # ==========================================

    n_iters = 50

    print("Starting XLA Profiling...")

    profile_result = profile_compiled_function(
        compiled_fn=compiled_inference,
        args=(params, x_jax),
        nrepeat=n_iters,
    )

    print("\n--- Profiling Summary ---")
    print(f"迭代次数 (Steps)         : {profile_result['nrepeat']}")
    print(f"最佳 XLA 推理耗时 (Min)  : {profile_result['min_time_ms']:.4f} ms")
    print(f"平均 XLA 推理耗时 (Avg)  : {profile_result['avg_time_ms']:.4f} ms")
    print(f"推理耗时标准差 (Std)     : {profile_result['std_time_ms']:.4f} ms")

    if "trace_dir" in profile_result:
        print(f"Profile Traces 保存路径  : {profile_result['trace_dir']}")


if __name__ == "__main__":
    benchmark()