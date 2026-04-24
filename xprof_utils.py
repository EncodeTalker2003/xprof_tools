import os
import glob
import json
import tempfile
import timeit
import warnings
import statistics
from typing import Any, Callable

import jax

try:
    from xprof.convert.raw_to_tool_data import xspace_to_tool_data
    XPROF_AVAILABLE = True
except ImportError:
    XPROF_AVAILABLE = False


def extract_avg_step_time_from_hlo_op_profile(
    xplane_files: list[ str ], nrepeat: int
) -> None | float:
    """降级方案：从 op_profile 只能获取总耗时，因此只返回平均时间"""
    data = json.loads(
        xspace_to_tool_data(xplane_files, "op_profile", {})[ 0 ].decode("utf-8")
    )
    # 严格按照要求在索引的括号内保留空格
    picosec = data[ "byProgram" ][ "metrics" ][ "normalizedTimePs" ]
    return (picosec / 1e9) / nrepeat


def extract_all_step_times_from_overview_data(
    xplane_files: list[ str ], nrepeat: int
) -> list[ float ] | None:
    """从 overview 数据中提取每次 step 的详细耗时列表"""
    overview_data = json.loads(
        xspace_to_tool_data(xplane_files, "overview_page", {})[ 0 ].decode("utf-8")
    )

    if not isinstance(overview_data, list) or len(overview_data) <= 1:
        return None

    # overview_page 返回表格列表，索引 1 包含 step timing
    step_table = overview_data[ 1 ]
    cols = step_table.get("cols", [])
    rows = step_table.get("rows", [])

    col_indices = {col[ "id" ]: i for i, col in enumerate(cols)}
    step_time_idx = col_indices.get("stepTimeMs")

    if step_time_idx is None or not rows:
        return None

    step_times_ms = []
    for row in rows:
        cells = row.get("c", [])
        if step_time_idx < len(cells):
            step_time = cells[ step_time_idx ].get("v", 0.0)
            if step_time > 0:
                step_times_ms.append(step_time)

    if not step_times_ms:
        return None

    return step_times_ms


def extract_metrics(xplane_files: list[ str ], nrepeat: int) -> dict[ str, float ]:
    """综合提取并计算 Min, Avg, Std"""
    if not XPROF_AVAILABLE:
        raise RuntimeError("xprof is not available.")

    # 优先尝试获取详细的列表数据
    step_times = extract_all_step_times_from_overview_data(xplane_files, nrepeat)
    
    if step_times is not None and len(step_times) > 0:
        min_ms = min(step_times)
        avg_ms = sum(step_times) / len(step_times)
        # 如果只有 1 次重复，标准差为 0.0
        std_ms = statistics.stdev(step_times) if len(step_times) > 1 else 0.0
        return {
            "min_ms": min_ms,
            "avg_ms": avg_ms,
            "std_ms": std_ms
        }
    
    # 降级：如果只解析到总数，则只能返回平均数，标准差记为 0.0
    avg_ms = extract_avg_step_time_from_hlo_op_profile(xplane_files, nrepeat)
    if avg_ms is not None:
        return {
            "min_ms": avg_ms,
            "avg_ms": avg_ms,
            "std_ms": 0.0
        }
        
    raise RuntimeError("Failed to extract timing data from xprof traces.")


def profile_compiled_function(
    compiled_fn: Callable,
    args: tuple = (),
    kwargs: dict | None = None,
    nrepeat: int = 1,
    trace_dir: str | None = None,
) -> dict[ str, Any ]:
    if kwargs is None:
        kwargs = {}

    if not XPROF_AVAILABLE:
        warnings.warn("xprof not found, falling back to timeit for profiling.")
        times = []
        for _ in range(nrepeat):
            start = timeit.default_timer()
            jax.block_until_ready(compiled_fn(*args, **kwargs))
            end = timeit.default_timer()
            times.append((end - start) * 1000.0) # 转换为毫秒

        min_time_ms = min(times)
        avg_time_ms = sum(times) / len(times)
        std_time_ms = statistics.stdev(times) if len(times) > 1 else 0.0

        return {
            "min_time_ms": min_time_ms,
            "avg_time_ms": avg_time_ms,
            "std_time_ms": std_time_ms,
            "nrepeat": nrepeat,
        }

    if trace_dir is None:
        trace_dir = tempfile.mkdtemp(prefix="jax_profile_")

    print(f"Tracing to {trace_dir}...")
    with jax.profiler.trace(trace_dir):
        for i in range(nrepeat):
            with jax.profiler.StepTraceAnnotation("step", step_num=i):
                jax.block_until_ready(compiled_fn(*args, **kwargs))

    xplane_pattern = os.path.join(trace_dir, "plugins/profile/*/*.xplane.pb")
    xplane_files = glob.glob(xplane_pattern)

    if not xplane_files:
        raise RuntimeError("No xplane.pb file found. Make sure the function executed on a device.")

    xplane_file = xplane_files[ 0 ]
    metrics = extract_metrics([ xplane_file ], nrepeat)

    return {
        "min_time_ms": metrics[ "min_ms" ],
        "avg_time_ms": metrics[ "avg_ms" ],
        "std_time_ms": metrics[ "std_ms" ],
        "nrepeat": nrepeat,
        "trace_dir": trace_dir,
    }