import time
import math
from dataclasses import dataclass
from typing import Dict, Any, List, Tuple

import jax
import jax.numpy as jnp
from jax import lax

from xprof_utils import profile_compiled_function


# ==========================================
# 全局配置
# ==========================================

batch_size = 1
num_classes = 1000
input_height = 224
input_width = 224
input_channels = 3


@dataclass(frozen=True)
class MobileNetV2Config:
    num_classes: int = 1000
    input_channel: int = 32
    last_channel: int = 1280
    bn_eps: float = 1e-5

    # t, c, n, s
    inverted_residual_setting: Tuple[Tuple[int, int, int, int], ...] = (
        (1, 16, 1, 1),
        (6, 24, 2, 2),
        (6, 32, 3, 2),
        (6, 64, 4, 2),
        (6, 96, 3, 1),
        (6, 160, 3, 2),
        (6, 320, 1, 1),
    )


# ==========================================
# 基础算子
# ==========================================

def make_divisible(v: int, divisor: int, min_value=None) -> int:
    """
    等价于 PyTorch 代码中的 _make_divisible。
    """

    if min_value is None:
        min_value = divisor

    new_v = max(
        min_value,
        int(v + divisor / 2) // divisor * divisor,
    )

    if new_v < 0.9 * v:
        new_v += divisor

    return new_v


def conv2d_nchw(
    x: jax.Array,
    weight: jax.Array,
    stride: int = 1,
    padding: int = 0,
    groups: int = 1,
) -> jax.Array:
    """
    等价于 PyTorch:

        nn.Conv2d(..., bias=False)

    输入:
        x:
            NCHW

        weight:
            OIHW

    对 depthwise conv:
        groups = hidden_dim
        weight shape = (hidden_dim, 1, 3, 3)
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

    y = (x - running_mean) / sqrt(running_var + eps) * weight + bias
    """

    mean = running_mean[None, :, None, None]
    var = running_var[None, :, None, None]
    gamma = weight[None, :, None, None]
    beta = bias[None, :, None, None]

    return (x - mean) * lax.rsqrt(var + eps) * gamma + beta


def relu6(x: jax.Array) -> jax.Array:
    """
    等价于 PyTorch:

        nn.ReLU6(inplace=True)
    """

    return jnp.minimum(jnp.maximum(x, 0), 6)


def adaptive_avg_pool2d_1x1_nchw(x: jax.Array) -> jax.Array:
    """
    等价于 PyTorch:

        nn.AdaptiveAvgPool2d((1, 1))
    """

    return jnp.mean(
        x,
        axis=(2, 3),
        keepdims=True,
    )


def linear(
    x: jax.Array,
    weight: jax.Array,
    bias: jax.Array,
) -> jax.Array:
    """
    等价于 PyTorch:

        nn.Linear(in_features, out_features)

    PyTorch Linear weight shape:
        (out_features, in_features)

    forward:
        x @ weight.T + bias
    """

    return jnp.matmul(x, weight.T) + bias


# ==========================================
# 参数初始化
# ==========================================

def conv_kaiming_normal_fan_out(
    key: jax.Array,
    out_channels: int,
    in_channels_per_group: int,
    kernel_size: int,
    dtype=jnp.float32,
) -> jax.Array:
    """
    等价于 PyTorch:

        nn.init.kaiming_normal_(m.weight, mode='fan_out')

    对 Conv2d weight shape:
        (out_channels, in_channels_per_group, kH, kW)

    fan_out 按 PyTorch 的 Conv2d 权重 shape 计算：
        fan_out = out_channels * kH * kW
    """

    fan_out = out_channels * kernel_size * kernel_size
    std = math.sqrt(2.0 / fan_out)

    return jax.random.normal(
        key,
        shape=(
            out_channels,
            in_channels_per_group,
            kernel_size,
            kernel_size,
        ),
        dtype=dtype,
    ) * std


def bn_params(num_channels: int, dtype=jnp.float32) -> Dict[str, jax.Array]:
    """
    等价于 PyTorch BatchNorm2d 初始化：

        weight = 1
        bias = 0
        running_mean = 0
        running_var = 1
    """

    return {
        "weight": jnp.ones((num_channels,), dtype=dtype),
        "bias": jnp.zeros((num_channels,), dtype=dtype),
        "running_mean": jnp.zeros((num_channels,), dtype=dtype),
        "running_var": jnp.ones((num_channels,), dtype=dtype),
    }


def linear_normal_init(
    key_w: jax.Array,
    key_b: jax.Array,
    out_features: int,
    in_features: int,
    dtype=jnp.float32,
) -> Dict[str, jax.Array]:
    """
    等价于 PyTorch:

        nn.init.normal_(m.weight, 0, 0.01)
        nn.init.zeros_(m.bias)
    """

    weight = jax.random.normal(
        key_w,
        shape=(out_features, in_features),
        dtype=dtype,
    ) * 0.01

    bias = jnp.zeros(
        (out_features,),
        dtype=dtype,
    )

    return {
        "weight": weight,
        "bias": bias,
    }


# ==========================================
# MobileNetV2 JAX Model
# ==========================================

class MobileNetV2JAX:
    def __init__(self, config: MobileNetV2Config):
        self.config = config
        self.block_specs = self._build_block_specs()

    def _build_block_specs(self) -> List[Dict[str, Any]]:
        """
        构造和 PyTorch features 中 inverted residual blocks 对应的静态结构。
        """

        cfg = self.config
        specs = []

        input_channel = cfg.input_channel

        for t, c, n, s in cfg.inverted_residual_setting:
            output_channel = make_divisible(c, 8)

            for i in range(n):
                stride = s if i == 0 else 1
                hidden_dim = int(input_channel * t)
                use_res_connect = stride == 1 and input_channel == output_channel

                specs.append(
                    {
                        "inp": input_channel,
                        "oup": output_channel,
                        "stride": stride,
                        "expand_ratio": t,
                        "hidden_dim": hidden_dim,
                        "use_res_connect": use_res_connect,
                    }
                )

                input_channel = output_channel

        return specs

    def init_params(self, key: jax.Array) -> Dict[str, Any]:
        cfg = self.config
        keys = iter(jax.random.split(key, 512))

        params: Dict[str, Any] = {}

        # First layer:
        # Conv2d(3, 32, 3, 2, 1, bias=False)
        params["first_conv"] = {
            "weight": conv_kaiming_normal_fan_out(
                next(keys),
                out_channels=cfg.input_channel,
                in_channels_per_group=3,
                kernel_size=3,
            )
        }
        params["first_bn"] = bn_params(cfg.input_channel)

        # Inverted residual blocks
        params["blocks"] = []

        for spec in self.block_specs:
            params["blocks"].append(
                self._init_block_params(
                    keys,
                    spec,
                )
            )

        # Last conv:
        # Conv2d(input_channel, 1280, 1, 1, 0, bias=False)
        last_block_out = self.block_specs[-1]["oup"]

        params["last_conv"] = {
            "weight": conv_kaiming_normal_fan_out(
                next(keys),
                out_channels=cfg.last_channel,
                in_channels_per_group=last_block_out,
                kernel_size=1,
            )
        }
        params["last_bn"] = bn_params(cfg.last_channel)

        # Classifier:
        # Dropout(0.0) + Linear(1280, num_classes)
        params["classifier"] = linear_normal_init(
            next(keys),
            next(keys),
            out_features=cfg.num_classes,
            in_features=cfg.last_channel,
        )

        return params

    def _init_block_params(
        self,
        keys,
        spec: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        等价于 _inverted_residual_block 的参数初始化。
        """

        inp = spec["inp"]
        oup = spec["oup"]
        hidden_dim = spec["hidden_dim"]
        expand_ratio = spec["expand_ratio"]

        block: Dict[str, Any] = {}

        # expand_ratio != 1 时包含:
        # Conv2d(inp, hidden_dim, 1, 1, 0, bias=False)
        # BatchNorm2d(hidden_dim)
        # ReLU6
        if expand_ratio != 1:
            block["expand_conv"] = {
                "weight": conv_kaiming_normal_fan_out(
                    next(keys),
                    out_channels=hidden_dim,
                    in_channels_per_group=inp,
                    kernel_size=1,
                )
            }
            block["expand_bn"] = bn_params(hidden_dim)
        else:
            block["expand_conv"] = None
            block["expand_bn"] = None

        # Depthwise:
        # Conv2d(hidden_dim, hidden_dim, 3, stride, 1,
        #        groups=hidden_dim, bias=False)
        block["depthwise_conv"] = {
            "weight": conv_kaiming_normal_fan_out(
                next(keys),
                out_channels=hidden_dim,
                in_channels_per_group=1,
                kernel_size=3,
            )
        }
        block["depthwise_bn"] = bn_params(hidden_dim)

        # Project:
        # Conv2d(hidden_dim, oup, 1, 1, 0, bias=False)
        # BatchNorm2d(oup)
        block["project_conv"] = {
            "weight": conv_kaiming_normal_fan_out(
                next(keys),
                out_channels=oup,
                in_channels_per_group=hidden_dim,
                kernel_size=1,
            )
        }
        block["project_bn"] = bn_params(oup)

        return block

    def bn_forward(
        self,
        x: jax.Array,
        bn: Dict[str, jax.Array],
    ) -> jax.Array:
        return batch_norm_eval_nchw(
            x,
            bn["weight"],
            bn["bias"],
            bn["running_mean"],
            bn["running_var"],
            eps=self.config.bn_eps,
        )

    def block_forward(
        self,
        block_params: Dict[str, Any],
        spec: Dict[str, Any],
        x: jax.Array,
    ) -> jax.Array:
        """
        等价于 PyTorch inverted residual block 的 forward。

        如果 use_res_connect=True:
            return x + layers(x)
        否则:
            return layers(x)
        """

        out = x

        # Optional expansion
        if spec["expand_ratio"] != 1:
            out = conv2d_nchw(
                out,
                block_params["expand_conv"]["weight"],
                stride=1,
                padding=0,
                groups=1,
            )
            out = self.bn_forward(
                out,
                block_params["expand_bn"],
            )
            out = relu6(out)

        # Depthwise convolution
        out = conv2d_nchw(
            out,
            block_params["depthwise_conv"]["weight"],
            stride=spec["stride"],
            padding=1,
            groups=spec["hidden_dim"],
        )
        out = self.bn_forward(
            out,
            block_params["depthwise_bn"],
        )
        out = relu6(out)

        # Pointwise linear projection
        out = conv2d_nchw(
            out,
            block_params["project_conv"]["weight"],
            stride=1,
            padding=0,
            groups=1,
        )
        out = self.bn_forward(
            out,
            block_params["project_bn"],
        )

        if spec["use_res_connect"]:
            out = x + out

        return out

    def forward(
        self,
        params: Dict[str, Any],
        x: jax.Array,
    ) -> jax.Array:
        """
        等价于 PyTorch Model.forward。

        输入:
            x shape = (batch_size, 3, 224, 224)

        输出:
            x shape = (batch_size, num_classes)
        """

        # features[0:3]:
        # Conv2d -> BatchNorm2d -> ReLU6
        x = conv2d_nchw(
            x,
            params["first_conv"]["weight"],
            stride=2,
            padding=1,
            groups=1,
        )
        x = self.bn_forward(
            x,
            params["first_bn"],
        )
        x = relu6(x)

        # Inverted residual blocks
        for block_params, spec in zip(
            params["blocks"],
            self.block_specs,
        ):
            x = self.block_forward(
                block_params,
                spec,
                x,
            )

        # Last layers:
        # Conv2d -> BatchNorm2d -> ReLU6
        x = conv2d_nchw(
            x,
            params["last_conv"]["weight"],
            stride=1,
            padding=0,
            groups=1,
        )
        x = self.bn_forward(
            x,
            params["last_bn"],
        )
        x = relu6(x)

        # AdaptiveAvgPool2d((1, 1))
        x = adaptive_avg_pool2d_1x1_nchw(x)

        # x.view(x.size(0), -1)
        x = jnp.reshape(
            x,
            (
                x.shape[0],
                -1,
            ),
        )

        # Dropout(0.0) 在 eval/inference 下等价于 no-op
        x = linear(
            x,
            params["classifier"]["weight"],
            params["classifier"]["bias"],
        )

        return x


# ==========================================
# Benchmark
# ==========================================

def benchmark():
    print("Initializing pure JAX MobileNetV2 Model...")

    config = MobileNetV2Config(
        num_classes=num_classes,
    )

    model = MobileNetV2JAX(config)

    print("Initializing JAX parameters and input...")

    key = jax.random.PRNGKey(42)
    key_params, key_x = jax.random.split(key, 2)

    params = model.init_params(key_params)

    x_jax = jax.random.normal(
        key_x,
        shape=(
            batch_size,
            input_channels,
            input_height,
            input_width,
        ),
        dtype=jnp.float32,
    )

    def inference_step(w, x_in):
        return model.forward(
            w,
            x_in,
        )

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

    print("Warming up...")

    for _ in range(1000):
        out = compiled_inference(
            params,
            x_jax,
        )

    jax.block_until_ready(out)

    print("Warmup complete.")

    # ==========================================
    # Profiling
    # ==========================================

    n_iters = 1000

    print("Starting XLA Profiling...")

    profile_result = profile_compiled_function(
        compiled_fn=compiled_inference,
        args=(
            params,
            x_jax,
        ),
        nrepeat=n_iters,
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