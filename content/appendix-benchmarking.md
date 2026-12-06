GPU 核函数优化涉及两个相互独立的问题：该操作运行得有多快，以及时间消耗在哪里。基准测试（benchmark）回答第一个问题；性能剖析（profile）帮助回答第二个问题。

一次 Python 调用并不必然对应单个 GPU 核函数。它可能会启动多个核函数、入队内存拷贝，或者等待 GPU 任务完成。在计时之前，必须明确这些步骤中哪些属于该操作，并对所有实现使用相同的边界。

性能建模章节使用屋顶线（Roofline）分析来推导计算与访存的理论上限。本章将重点转向实验方法：界定计时边界、选择预热（warm-up）与重复（repeat）预算，以及解读性能分析器（profiler）报告。

## 将测量与诊断分离

本工作流中的各类工具各自承担不同的职责：

| 工具 | 核心问题 |
|---|---|
| CUDA 事件（CUDA events） | 在被测区间内经过了多少 GPU 流（stream）时间？流是按序排队的 GPU 工作队列。 |
| 同步挂钟计时器（Synchronized wall-clock timer） | 从发起主机端调用到完成该调用所需的全部 GPU 工作，一共经过了多少挂钟时间？ |
| Proton（由 Triton 提供） | 启动了哪些 GPU 核函数、各自调用了多少次，以及哪些核函数占据了大部分耗时？ |
| Nsight Systems | 主机端工作、流、内存拷贝、核函数以及通信在时间线上是如何重叠的？ |
| Nsight Compute（`ncu`） | 所选核函数内部正在执行什么操作，下一步应当排查哪项硬件资源或停顿（stall）？ |
| IKET（可选） | 在加入核内标记后，各个被标记的阶段何时运行，不同 Warp 角色在哪里等待或重叠？ |

## 计时前先验证正确性

在测量性能之前，务必先验证正确性：

1. 构造具有代表性的输入，包括相关的边界情况。
2. 运行待测实现并进行同步，以确保 GPU 任务已完成。
3. 在声明的误差容限（tolerance）下将输出与参考结果进行比对。
4. 如果核函数会向已有输出中累加，或原地（in-place）修改输入，则在每次正确性检查之前恢复相同的初始状态。

对于自定义 GEMM，设 `actual` 为待测实现的输出。一种可行的参考实现是在 FP32 精度下计算 PyTorch GEMM，然后再转换到目标输出类型：

```python
import torch


torch.set_float32_matmul_precision("highest")
actual = my_gemm(a, b)  # replace with your implementation
torch.cuda.synchronize()
expected = torch.mm(a.float(), b.float()).to(actual.dtype)
rtol = 1e-2  # example only; adjust for the output dtype, accumulation, and shape
atol = 1e-2
torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)
```

`torch.set_float32_matmul_precision("highest")` 可防止 PyTorch 在此 CUDA FP32 参考计算中采用降低精度的内部计算。示例中的 `rtol` 和 `atol` 分别指定相对误差容限和绝对误差容限。`1e-2` 仅作为实用起点，请根据输出数据类型、累加方式、张量形状及算子契约进行调整。在同一组对比实验中，应当始终使用相同的参考实现与误差容限。

请将参考计算与结果比对放在计时区间之外。状态重置是否计入耗时，取决于下一节中定义的操作边界。

## 界定计时边界

在计时之前，应先定义构成单次被测操作的工作范围。它可以只包含单个核函数，也可以包含产生完整结果所需的全部核函数、内存拷贝与状态重置。请明确说明编译、输入构造、内存分配或数据类型转换是否属于该操作。只有当不同实现在被测边界内完成相同的工作时，它们之间才具有直接可比性。

本章后面的 GEMM 加 ReLU 示例可以采用三种不同的边界：围绕 `torch.mm` 放置 CUDA 事件，测量的是 GEMM 的 GPU 流时间；围绕整个 `run()` 放置事件，测量的是 GEMM 加 ReLU 的 GPU 流时间；在 `run()` 之前启动 CPU 计时器并在同步后停止，测量的则是单次 Python 调用的端到端延迟。默认情况下，矩阵分配与预热均位于这三种边界之外。

明确测量范围后，选择相应的计时器：

- **CUDA 事件（CUDA events）** 在 GPU 流到达两个时间点时记录时间戳。它们可用于测量设备时间线上围绕单个核函数或完整算子的时间间隔。该间隔内的核函数、内存拷贝以及流的空闲间隙都会被计入。对于多流操作，所有参与流上的工作都必须排布在起始事件之后，并在记录结束事件之前全部完成。
- **同步挂钟计时器（synchronized wall-clock timer）** 在主机端调用开始前启动，并在该调用所需的全部 GPU 工作完成后停止。它还包含 Python 调度（dispatch）、CUDA 启动（launch）以及等待 GPU 完成的开销，因此适用于测量端到端调用延迟。

例如，如果流在主机提交下一次启动之前就已经到达起始事件，那么这段流的空闲时间也会留在 CUDA 事件区间内。因此，CUDA 事件区间并不一定等同于性能分析器中某个核函数从开始到结束的执行区间。

## 测量 GPU 时间与单次调用延迟

### 使用 CUDA 事件测量 GPU 流时间

CUDA 启动通常是异步的，因此未同步的 CPU 计时器可能会在 GPU 完成之前就停止，测得的大多是主机端提交时间。[PyTorch CUDA 语义文档](https://docs.pytorch.org/docs/stable/notes/cuda.html#asynchronous-execution)对此行为进行了说明。下面的基准测试使用 CUDA 事件测量当前流上的经过时间。

这段可运行的 CUDA 事件基准测试会分配矩阵、执行预热、分五轮测量 FP16 GEMM，并报告各轮结果的中位数：

```python
from statistics import median

import torch


a = torch.randn((2048, 2048), device="cuda", dtype=torch.float16)
b = torch.randn((2048, 2048), device="cuda", dtype=torch.float16)
c = torch.empty((2048, 2048), device="cuda", dtype=torch.float16)


def gemm():
    torch.mm(a, b, out=c)


def measure_batch_ms(fn, calls):
    """Return mean CUDA event time per call for one batch of back-to-back calls, in ms."""
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    start.record()
    for _ in range(calls):
        fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / calls


warmup_calls = 500
repeat = 100
rounds = 5

for _ in range(warmup_calls):
    gemm()
torch.cuda.synchronize()

samples_ms = [measure_batch_ms(gemm, repeat) for _ in range(rounds)]

print(f"device: {torch.cuda.get_device_name()}")
print(f"calls per round: {repeat}")
print("round samples (ms):", [round(x, 4) for x in samples_ms])
print(f"median CUDA event time: {median(samples_ms):.4f} ms")
```

`measure_batch_ms` 在当前 CUDA 流上记录起始和结束事件，并将两者之间的经过时间除以调用次数。其结果是连续背靠背（back-to-back）调用中每次 GEMM 的平均 GPU 流时间。`end.synchronize()` 让 CPU 等待该轮 GPU 工作完成，以便读取事件计时结果。

`warmup_calls=500` 和 `repeat=100` 均为调用次数；`rounds=5` 请求执行五个独立的测量批次。这些数值来源于 B200 上的稳定性测试：在 50 次预热调用后结果仍在下降，到 500 次时趋于稳定，且 `repeat=100` 比 `repeat=10` 更稳定。对于其他工作负载，应先增大 `warmup_calls` 直至前几轮不再漂移；若波动依然较大，再增大 `repeat` 或 `rounds`。如果随着运行时间拉长，耗时出现系统性偏移，请检查温度、功耗和时钟频率状态。

这段代码始终复用相同的矩阵，因此它代表的是输入重复出现的热缓存（warm-cache）工作负载。这些访问是否真的命中缓存，仍取决于本次计算重复访问的总数据量以及硬件缓存容量。

下面的辅助函数依赖 `pytest`；在运行示例之前请先执行 `pip install pytest` 安装。

本书使用 TVM 的 [`tvm_tirx.testing.bench.bench`](https://github.com/apache/tvm-tirx/blob/main/python/tvm_tirx/testing/bench.py) 来处理预热、重复计时与统计汇总。传入的函数仅负责启动已准备好的实现；输入、输出与工作空间（workspace）均保持在计时区间之外。与上面的手动热缓存示例不同，`bench` 在每次被测调用前会写入一块 256 MiB 的缓冲区，以减少对前一次调用遗留在 L2 缓存中数据的复用，然后再记录独立的 CUDA 事件区间：

```python
from tvm_tirx.testing.bench import bench


# Reuse gemm from above. For a custom TIRx kernel, substitute its no-argument callable.
run = gemm
result = bench(
    {"gemm": run},
    timer="event",
    warmup=25,
    repeat=100,
    rounds=5,
    cooldown_s=1.0,
)

print(result["impls"]["gemm"])           # five-round mean, in us
print(result["round_samples"]["gemm"])  # result from each round
```

`warmup=25` 和 `repeat=100` 是以毫秒为单位的时间预算。事件计时器会通过一次简短的校准运行将其换算为调用次数。报告的事件区间仅覆盖被测调用本身；用于降低 L2 复用的 256 MiB 写入发生在每个起始事件之前。`rounds=5` 表示执行五轮，且 `cooldown_s=1.0` 会在每轮开始前暂停冷却。`impls` 存储五轮的均值，而 `round_samples` 存储每一轮的独立结果。请按照与上文相同的稳定性标准调整时间预算与轮数，并对所有实现保持一致的设置。

TIRx-kernels 中的 `run_bench` 入口同样使用该辅助函数。在非分布式模式下，省略 `timer` 参数会默认选择 Proton；若需测量 CUDA 事件区间，请显式指定 `timer="event"`。重复调用的原地（in-place）核函数仍需遵守前文的重置规则：如果重置发生在被测函数内部，其开销就属于该操作的一部分。

### 测量单次调用的端到端时间

使用同步挂钟计时器可以测量从 Python 调用开始直至其 GPU 工作结束的完整时间间隔。以下代码沿用上文定义并已预热好的 `gemm()`：

```python
from statistics import median
import time

import torch


def measure_single_call_ms(fn, samples=20):
    values = []
    for _ in range(samples):
        torch.cuda.synchronize()  # exclude unfinished work from earlier calls
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()  # wait for this call's GPU work
        values.append((time.perf_counter() - t0) * 1e3)
    return values


host_samples_ms = measure_single_call_ms(gemm)
print("single-call samples (ms):", [round(x, 4) for x in host_samples_ms])
print(f"median end-to-end time: {median(host_samples_ms):.4f} ms")
```

第一次同步将之前未完成的工作排除在本次测量之外。第二次同步确保本次 GEMM 在计时器停止前全部执行完毕。每个样本仅包含恰好一次调用，因此结果涵盖了 Python 调用、CUDA 启动、GPU 执行以及等待完成的全部时间。相比之下，前文的 CUDA 事件基准测试报告的是连续背靠背调用中每次 GEMM 的平均 GPU 流时间。

同一组对比中的每个实现都必须使用相同的计时器与计时边界。如果同时报告两种结果，请分别命名为*CUDA 事件 GPU 时间（CUDA event GPU time）*和*单次调用端到端时间（single-call end-to-end time）*，使它们不同的测量边界一目了然。

### 进阶：测量多流操作的耗时

当单个操作向多个 CUDA 流提交工作时，事件依赖关系必须确保每个分支都在起始事件之后开始，并在记录结束事件之前完成。在下面这个示例中，`sin` 和 `cos` 在两个独立的流上运行，计时流等待两个分支都完成后再将结果相加：

```python
import torch


x = torch.randn(1 << 20, device="cuda")
left = torch.empty_like(x)
right = torch.empty_like(x)
output = torch.empty_like(x)

stream_left = torch.cuda.Stream()
stream_right = torch.cuda.Stream()
timing_stream = torch.cuda.current_stream()

start = torch.cuda.Event(enable_timing=True)
left_done = torch.cuda.Event()
right_done = torch.cuda.Event()
end = torch.cuda.Event(enable_timing=True)


def measure_operation_ms():
    torch.cuda.synchronize()
    start.record(timing_stream)

    stream_left.wait_event(start)
    with torch.cuda.stream(stream_left):
        torch.sin(x, out=left)
    left_done.record(stream_left)

    stream_right.wait_event(start)
    with torch.cuda.stream(stream_right):
        torch.cos(x, out=right)
    right_done.record(stream_right)

    timing_stream.wait_event(left_done)
    timing_stream.wait_event(right_done)
    torch.add(left, right, out=output)

    end.record(timing_stream)
    end.synchronize()
    return start.elapsed_time(end)


elapsed_ms = measure_operation_ms()
torch.testing.assert_close(output, torch.sin(x) + torch.cos(x))
print(f"multi-stream operation: {elapsed_ms:.4f} ms")
```

`start` 是公共的起始信号。`left_done` 和 `right_done` 分别标记两个分支的结束。计时流等待这两个完成事件，执行最终的加法，然后记录 `end`。每次 `wait_event` 仅在 GPU 侧建立依赖，CPU 可以继续提交工作；只有 `end.synchronize()` 会让 CPU 阻塞等待。

其事件依赖图如下：

```text
timing stream: start ──────────── wait(left_done, right_done) ─ add ─ end
left stream:          wait(start) ─ sin ─ left_done
right stream:         wait(start) ─ cos ─ right_done
```

这种依赖结构允许两个分支并发执行；实际是否重叠取决于它们的 GPU 资源占用情况。请通过 Nsight Systems 时间线确认真实的执行调度。若要用于正式报告，应先多次调用 `measure_operation_ms()` 进行预热，再重复调用采集多个单次样本，并报告其中位数与波动范围。

#### 单流内的程序化依赖启动（PDL）

程序化依赖启动（Programmatic Dependent Launch，PDL）可供显式启用该特性的自定义 CUDA 及 DSL 启动路径使用。主核函数（primary kernel）与次核函数（secondary kernel）被提交到同一个流中。主核函数发出触发信号（trigger）后，次核函数即可开始执行不依赖于主核函数结果的准备工作；在真正消费主核函数结果之前，次核函数再等待 PDL 依赖满足。

```text
primary:   initial work ─ trigger ─ remaining work
secondary:                    preamble ─ wait ─ dependent work
```

在启动主核函数前记录 `start`，在启动次核函数后记录 `end`。所得的 CUDA 事件区间测量的是整个启动序列的 GPU 流经过时间。由于两个核函数可能发生重叠，它们在性能分析器中各自持续时间的总和可能会超过完整操作的实际延迟。请使用 Nsight Systems 时间线来确认实际观测到的重叠情况。

PDL 为并发执行创造了机会，但运行时仍可能将两个核函数串行化。因此，无论核函数重叠执行还是被运行时串行化，都必须验证正确性。上述 `torch.cuda.Stream` 接口并未暴露 PDL 启动属性，需由自定义 CUDA 或 DSL 实现提供。具体启用细节请参阅 [CUDA 编程指南](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/programmatic-dependent-launch.html)。

## 保持基准测试条件一致

以上示例测量的是完成内存分配与预热后的重复调用。如果目标是首次调用延迟或完整的应用路径，请将相关的 CUDA 初始化、JIT 编译和自动调优（autotuning）纳入计时边界，并单独报告该结果。

保留每一轮的独立结果，并说明汇总指标采用的是中位数还是均值。如果各轮结果持续呈现单调趋势，请在汇总全部测量数据之前检查预热、温度和时钟状态。在对比多个实现时，应交替排列它们的测量顺序，避免某个实现始终在设备较冷或较热的状态下接受测试。

在整个对比过程中使用统一的缓存策略。手动示例反复复用同一组矩阵，因而模拟的是热缓存工作负载，不过实际命中率仍取决于重复访问的总数据量与缓存容量。TVM 0.26 的 CUDA 事件计时器和 Proton 计时器则会在每次被测调用前写入一块 256 MiB 缓冲区以降低 L2 复用；该写入位于计时区间之外。请根据目标应用场景选择合适的策略。`torch.cuda.empty_cache()` 仅从 PyTorch 内存分配器中释放未使用的显存块，GPU L2 缓存中的内容仍由硬件缓存策略管理。

此外，在各实现之间还应统一以下条件：

- **数值语义：** 输入与输出的数据类型、内存布局（layout）、转置约定、对齐方式、累加精度、缩放因子（scale）、掩码（mask）、尾声操作（epilogue）、输出定义以及精度容限；
- **测量范围：** 是否包含内存分配、类型转换、状态重置、辅助核函数、通信及同步；
- **调优条件：** 工作空间（workspace）上限、是否允许按形状（per-shape）自动调优，以及分配给各个实现的搜索预算。

记录 GPU 型号、驱动版本、CUDA、框架与编译器版本，以及数据类型、张量形状、时钟频率和功耗设置。对于算法库基线，还应记录库版本、所选算法及工作空间大小。自动调优可以在计时区间之外运行，但其搜索预算与最终配置仍属于实验设置的一部分。

## 将延迟换算为吞吐量

吞吐量等于明确定义的工作量除以测得的延迟。对于一个 $M\times K$ 矩阵与一个 $K\times N$ 矩阵相乘，若测得延迟为 `t_us`（微秒）：

```text
TFLOP/s = 2 × M × N × K / t_us / 10^6
```

分子与计时边界必须描述同一份工作。下文完整的 GEMM 加 ReLU 操作耗时 105.152 μs。用 $2\times4096^3$ 除以该时长可得到约 1307 TFLOP/s，但这只是*有效吞吐量（effective throughput）*：即 GEMM 的计算量除以完整操作的耗时。分母对应整个操作的时间，因而包含了 ReLU。若要报告 GEMM 核函数自身的 TFLOP/s，计时区间就必须仅覆盖 GEMM。

报告 TFLOP/s、GB/s 或 tokens/s 的表格应同时给出底层延迟测量值，并说明工作量的统计口径。对于注意力（attention）算子和融合核函数，还应注明分子代表的是完整的稠密问题规模、实际被选中的元素，还是核函数实际执行的计算量。相应的公式与屋顶线分析可参见性能建模章节。

## 使用 Proton 定位最耗时的核函数

从此处开始，基线测试、Proton、Nsight Systems 和 Nsight Compute 都将运行 `appendix/nsys_example.py` 中的同一个操作：将两个 $4096\times4096$ 的 BF16 矩阵相乘，然后对结果应用 ReLU。输入、中间结果和输出都在计时或采集开始前分配完毕。脚本中的操作定义如下：

```python
def run():
    with torch.cuda.nvtx.range("BF16 GEMM"):
        torch.mm(a, b, out=c)
    with torch.cuda.nvtx.range("ReLU"):
        torch.clamp_min(c, 0, out=output)
```

在任何计时或性能剖析运行之前，脚本会先执行一次操作并同步，然后计算 FP32 的 `torch.mm` 参考值、施加 ReLU、转换为 BF16，并以 `rtol=2e-2`、`atol=1e-2` 与输出比对。若结果不匹配，命令会在基准测试或性能分析器启动前中止。这一预检步骤既不在基线计时区间内，也不在下文的采集范围内。

前文的 $2048\times2048$ FP16 示例只是计时 API 的独立演示。以下结果均基于该 BF16 操作，不混用两个工作负载。

### 建立无剖析开销的基线

在探究时间花在哪里之前，先在正常执行状态下测量完整操作的耗时：

```bash
python appendix/nsys_example.py \
  --size 4096 \
  --warmup-calls 500 \
  --event-samples 20
```

500 次预热调用在测量开始前全部完成。随后每个样本使用一对 CUDA 事件包裹单次 GEMM 加 ReLU 操作。在 B200 上一次典型运行的结果为：

```text
median=105.152 us, min=103.136 us, max=131.200 us
```

评估后续代码修改时，请以中位数作为参考基准；最小值与最大值反映了样本波动。该基线覆盖完整的 GEMM 加 ReLU 操作，而下文的剖析表来自独立的采集运行，报告的是各个单独核函数的耗时。

### 使用 Proton 对比操作内的各个核函数

Proton 报告每个核函数的调用次数、平均耗时与累计耗时。运行之前，请确认环境中已安装与 TVM 兼容的 Triton；Proton 与 `proton-viewer` 随 Triton 一同提供。查看器还需要两个 Python 包：

```bash
python -m pip install pandas llnl-hatchet
```

脚本的 `--proton-calls` 模式复用同一个 `run()`，先完成预热，随后对 100 次操作调用进行剖析并输出 `operator.hatchet`：

```bash
python appendix/nsys_example.py \
  --size 4096 \
  --warmup-calls 500 \
  --proton-calls 100
```

这里的 `warmup-calls` 和 `proton-calls` 都是调用次数，而 `bench` 中同名的预热和重复参数则是毫秒预算。生成报告后，运行：

```bash
proton-viewer --list operator.hatchet
proton-viewer --metrics time/ms,count --print-sorted operator.hatchet
proton-viewer --metrics avg_time/us,time/ms --print-sorted operator.hatchet
```

`proton-viewer` 会打印两张独立的表格。先通过完整的核函数名在 `count,time/ms` 输出中确认调用次数与累计耗时，再到 `avg_time/us,time/ms` 输出中找到同一行以读取平均耗时。选择优化目标时应主要看 `time/ms`，它表示该核函数在 100 次操作中累计消耗的总时间；`avg_time/us` 报告的则是单次调用均值。下面的展示合并了两张表格，并为便于阅读缩短了核函数名称：

```text
target_operation               calls    avg/us    total/ms
├── GEMM kernel                  100      87.00        8.700
└── ReLU kernel                  100      11.71        1.171
```

首先确认预期的两个核函数均已出现且各自被调用了 100 次，然后比较累计时间。GEMM 占据了绝大部分耗时，因此成为深入分析的目标。在使用 NCU 对其进行深度剖析之前，先使用 Nsight Systems 确认核函数的执行顺序与间隙，并将单次操作中的每个核函数与其主机端启动 API 关联起来。

这种手动 Proton 会话保留了正常的缓存状态，不同于 `bench(timer="proton")`——后者会在每次被测调用前写入 256 MiB 缓冲区。请使用同一份 Proton 报告中的数值对核函数进行排序；而对比不同实现时，仍应使用上文覆盖完整操作的 CUDA 事件基线。

## 使用 Nsight Systems 分析应用时间线

Proton 提供了聚合排序，但它无法展示核函数的执行顺序、间隙、内存拷贝或主机等待。Nsight Systems 通过时间线来回答这些问题。

### 为目标操作采集时间线

脚本的 `--profile-once` 模式会在性能分析器尚未激活时执行预热并等待其完成，随后在 `cudaProfilerStart()` 与 `cudaProfilerStop()` 之间提交恰好一次 GEMM 加 ReLU 操作：

```python
def run_once_for_profiler(run, *, warmup_calls):
    for _ in range(warmup_calls):
        run()
    torch.cuda.synchronize()

    cudart = torch.cuda.cudart()
    cudart.cudaProfilerStart()
    with torch.cuda.nvtx.range("target operation"):
        run()
        torch.cuda.synchronize()
    cudart.cudaProfilerStop()
```

NVTX 区间使目标操作在时间线中易于定位。在区间内进行同步，可确保两个核函数在采集停止前全部执行完毕。`cudaProfilerStart()` 与 `cudaProfilerStop()` 仅用于界定采集范围，本身并不执行计时。

以下命令运行该脚本并生成 `reports/target-timeline.nsys-rep`：

```bash
mkdir -p reports
nsys profile \
  --trace=cuda,nvtx \
  --sample=none \
  --cpuctxsw=none \
  --capture-range=cudaProfilerApi \
  --capture-range-end=stop \
  --output=reports/target-timeline \
  --force-overwrite=true \
  python appendix/nsys_example.py \
    --size 4096 \
    --warmup-calls 500 \
    --profile-once
```

`--capture-range=cudaProfilerApi` 将采集限制在 `cudaProfilerStart()` 与 `cudaProfilerStop()` 之间。`--trace=cuda,nvtx` 记录 CUDA API、GPU 活动以及 NVTX 区间。此处禁用了 CPU 采样与上下文切换追踪，使报告聚焦于 CUDA 时间线。如果该时间线中出现较长的 GPU 间隙，应再单独采集一份开启相关主机调度或操作系统运行时追踪的报告。

报告生成后，可在 Nsight Systems GUI 中打开其时间线：

```bash
nsys-ui reports/target-timeline.nsys-rep
```

### 在时间线中定位最耗时的核函数

以下报告采集自 NVIDIA B200，环境为 NVIDIA 驱动 595.58.03、CUDA 13.0、PyTorch 2.12.0+cu130 及 Nsight Systems 2025.6.3。

![实测 Nsight Systems 时间线：上方显示 CPU 侧 NVTX 区间与 CUDA API，下方显示同一条 GPU 流上的 GEMM 与 ReLU 执行区间](/assets/images/nsys_b200_timeline.svg)

`GPU stream 7` 中的 `7` 是本报告中的流标识符。两个核函数位于同一条流中，因此按提交顺序依次执行。下文使用的各项时间也可以从命令行提取：

```bash
nsys stats \
  --force-export=true \
  --format=column \
  --timeunit=us \
  --report cuda_gpu_sum \
  --report cuda_kern_exec_trace \
  --report cuda_api_trace \
  --report nvtx_gpu_proj_sum \
  --report nvtx_pushpop_trace \
  --report cuda_api_sum \
  reports/target-timeline.nsys-rep
```

`--force-export=true` 会根据当前的 `.nsys-rep` 重新生成 SQLite 数据，避免误用同名的旧 SQLite 文件。`cuda_gpu_sum` 汇总 GPU 活动；`cuda_kern_exec_trace` 将每次主机启动 API 与其对应的 GPU 核函数关联，并报告 `API Start`、`API Dur`、`Queue Dur`、`Kernel Start` 和 `Kernel Dur`；`cuda_api_trace` 给出每次 CUDA API 调用的起始时间与持续时间；两份 NVTX 报告分别提供区间的 GPU 投影汇总与主机侧记录；`cuda_api_sum` 汇总主机端 CUDA API。运行 `nsys stats --help-reports` 可列出当前安装版本支持的所有报告，再使用类似 `nsys stats --help-reports cuda_gpu_sum` 的命令查看具体报告的字段定义。

该命令会依次打印多张表格，按以下顺序提取数值：

1. 在 `cuda_gpu_sum` 中比较累计耗时，找出最耗时的 GPU 核函数。
2. 在 `cuda_kern_exec_trace` 中读取每个核函数的开始时间与持续时间，并确认其对应的主机启动 API。通过 `end = start + duration` 计算其结束时间，CUDA API 亦采用同样公式。
3. 将核函数间间隙计算为 `ReLU start - (GEMM start + GEMM duration)`。该计算直接使用 trace 中的时间戳与时长列。
4. 最后，结合 `nvtx_*` 报告、`cuda_api_trace` 和 `cuda_api_sum` 解读主机区间与同步 API。若要判断同步调用是否真的等待了 GPU，可将它在 `cuda_api_trace` 中的起始时间与最后一个核函数的结束时间进行比较。

`cuda_gpu_sum` 报告了两个核函数的执行时间：

| GPU 活动 | 次数 | GPU 持续时间 | 占所列 GPU 时间比例 |
|---|---:|---:|---:|
| BF16 GEMM | 1 | 92.608 μs | 89.4% |
| ReLU | 1 | 10.944 μs | 10.6% |

`cuda_kern_exec_trace` 将每个核函数与其启动 API 关联，并分别报告 API 时间、正向排队时间（positive queue time）和 GPU 执行时间。正向排队时间是从 API 返回到核函数稍后开始执行之间的间隔；如果核函数在 API 返回之前就已经启动，报告中就不会显示正向排队时间。排队时间本身并不一定是问题：新提交的核函数在 GPU 执行其他工作期间排队等待属于正常现象，且仅凭该字段无法判断具体依赖关系。

| 核函数 | API 时间 | 正向排队时间 | GPU 执行时间 |
|---|---:|---:|---:|
| BF16 GEMM | 50.717 μs | — | 92.608 μs |
| ReLU | 13.474 μs | 5.074 μs | 10.944 μs |

按以下顺序解读结果：

1. **先确定分析目标。** GEMM 占两个核函数总执行时间的 89.4%，因此 GEMM 成为 NCU 的分析目标。
2. **区分 API 时间与 GPU 时间。** GEMM 的启动 API 在主机端耗时 50.717 μs，而 GPU 执行 GEMM 耗时 92.608 μs，这是两个不同的时间区间。ReLU 的 5.074 μs 正向排队时间表明，它在启动 API 返回后短暂等待了一会儿才在 GPU 上开始执行。
3. **检查核函数之间的间隙。** 两者时长之和为 103.552 μs，而从 GEMM 开始到 ReLU 结束的 GPU 总跨度为 103.776 μs，其间仅留下 0.224 μs 的间隙。
4. **按计时边界解读主机区间。** 图中 `target operation` 主机区间覆盖了 Python/PyTorch 调度、两次核函数启动以及同步 API。由于 `cudaDeviceSynchronize` 在 ReLU 结束之后才开始，其测得时长主要反映主机侧 API 开销，GPU 执行此时已经完成。

### 区分累计耗时与最慢单次调用

“最耗时”既可以指累计持续时间最长的活动，也可以指某一组中最慢的一次调用，或者时间线上的某次具体调用。不同问题对应不同的字段：

| 问题 | 报告或字段 | 解读方式 |
|---|---|---|
| 哪项 GPU 活动累计消耗的时间最多？ | `cuda_gpu_sum` 中的 `Total Time` | 该汇总行中所有实例持续时间的总和。用于初筛优化目标；仅比较核函数时可使用 `cuda_gpu_kern_sum`。 |
| 某一汇总行中最慢的单个实例耗时多久？ | `cuda_gpu_sum` 或 `cuda_gpu_kern_sum` 中的 `Max` | 该行所有实例中的最大时长。它给出耗时数值，但不标识具体是哪一次调用。 |
| 具体是哪一次核函数调用最慢？ | `cuda_kern_exec_trace` 中的 `Kernel Dur` | 每一行对应一次启动。借助 `Kernel Start`、PID/TID 及启动 API 进行定位。在 GUI 中，先缩放到完整目标区间，右键点击相应的 GPU 行，选择 `Show in Events View`，按 `Duration` 排序，双击事件即可跳回其在时间线上的位置。 |

`cuda_gpu_sum` 中的 `Time` 字段表示该行 `Total Time` 占所有列出行的 `Total Time` 之和的百分比。它既不是应用挂钟时间的占比，也不是 GPU 利用率。
并发流上的活动可以相互重叠，因此它们的时长之和未必等于实际经过的时间，累计开销最大的活动也未必位于端到端关键路径（critical path）上。应使用汇总表筛选候选目标，使用时间线识别关键路径上的工作，并使用无剖析开销的基线验证优化是否真正降低了操作延迟。在本例中，每个核函数仅运行一次，因此 `Total Time`、`Max` 以及该次调用的 `Kernel Dur` 相等；当采集包含重复启动时，这些字段便可能出现差异。

### 诊断 GPU 时间线中的长间隙

单条流上出现空白区间并不能证明整张 GPU 处于空闲状态。例如：

```text
Stream 7:  Kernel A █████                         Kernel B ████
Stream 8:             Kernel C ██████████████████
```

Stream 7 在两个核函数之间没有任务，但另一条流上正在运行 Kernel C。应当展开目标 GPU 下的所有相关流与引擎，检查核函数、memcpy/memset 操作、通信以及已采集的其他上下文和进程的活动。只要存在任何活动与该区间重叠，设备就并非空闲，不过 Stream 7 上的间隙仍可能位于关键路径上而值得排查。仅当已采集轨迹中没有任何 GPU 活动时，才称其为设备级间隙（device-wide gap），且该结论仅限于已采集的范围——未被采集的进程或上下文仍可能在使用 GPU。如果怀疑其他 CUDA 上下文在争抢设备，请使用 `--gpuctxsw=true` 单独采集一份诊断报告。

完整的决策树如下。末尾的三个时段并非互斥，单个间隙可能按顺序包含其中多个时段：

```text
A gap appears on one stream
└─ Does any other captured GPU activity overlap it?
   ├─ Yes: not device-wide idle; determine whether this stream is on the critical path
   │       and whether the overlap is useful
   └─ No: a device-wide gap within the report's visible scope
      └─ Correlate the following operation B, then split the gap using its timestamps
         ├─ A end → B API Start (if positive): host has not entered B's launch API
         ├─ gap ∩ [B API Start, B API end]: the launch API overlaps the gap
         └─ max(A end, B API end) → B start (if positive): the part of the queue interval
            that lies inside the gap
```

确认已采集轨迹中存在设备级间隙后，找到间隙之后的第一个 GPU 操作，并沿其关联关系追溯回提交该操作的主机线程。举一个具体例子，假设轨迹包含以下时间戳：

```text
A end = 20 us
B API Start = 95 us, API Dur = 3 us, B API end = 98 us
B Kernel Start = 100 us
```

GPU 间隙为 $100 - 20 = 80$ μs。在这段区间里，75 μs 消耗在进入 B 的启动 API 之前，3 μs 与启动 API 重叠，另有 2 μs 落在 API 返回与 B 开始执行之间。因此主导延迟位于启动之前，应首先排查为何主机没能更早进入 B 的启动 API：

```text
A end ─────────── API Start ─────────── API end ─────────── B start
       pre-launch host delay    launch API       reported queue interval
```

1. 若 `API Start > A end`，检查从 `A end` 到 `API Start` 的区间。排查 Python 或框架开销、CPU 同步、提交线程是否正在 CPU 上运行还是被调度器换出，以及实际是否由另一个线程负责提交。
2. 若启动 API 与间隙重叠，结合 `API Dur`、线程状态和调用栈，区分 API 内部工作、CPU 调度延迟、运行时阻塞以及性能分析器开销。
3. 若 `API end < B start`，只有从 `max(A end, API end)` 到 `B start` 的这段区间同时属于 GPU 间隙与报告的排队区间。应检查同一流上更早的工作、CUDA 事件或流依赖（如 `cudaStreamWaitEvent`）、未被采集的上下文，以及 GPU 调度或资源争用。

`Queue Dur` 仅测量从启动 API 结束到核函数开始之间的正向间隔。由于核函数是在 API 调用期间的某个时刻入队的，`Queue Dur` 并不能覆盖完整的排队过程；它既不能证明存在依赖，也不等于 GPU 间隙。在本报告中，ReLU 的 `Queue Dur` 为 5.074 μs，但 GEMM 与 ReLU 之间的 GPU 间隙仅有 0.224 μs——大部分排队区间都与 GEMM 的执行过程重叠。

上面的轻量级采集特意禁用了 CPU 采样与上下文切换追踪。它非常适合作为定位 GPU 间隙的第一步，但本例中 0.224 μs 的间隙以及单次简短的 `--profile-once` 采集时间太短，不足以获得有意义的周期性 CPU 采样数据。对于能够稳定复现长间隙的工作负载，应采集足够多的重复次数或足够长的目标区间。在 Linux 上，下面这份第二遍诊断模板增加了操作系统运行时（OS runtime）追踪、线程调度以及原生 CPU 调用栈回溯：

```bash
nsys profile \
  --trace=cuda,nvtx,osrt \
  --sample=process-tree \
  --osrt-threshold=1000 \
  --capture-range=cudaProfilerApi \
  --capture-range-end=stop \
  --output=reports/gap-diagnosis \
  --force-overwrite=true \
  python path/to/gap_reproducer.py
```

该模板假设复现脚本使用 `cudaProfilerStart()` 和 `cudaProfilerStop()` 界定了目标区间；否则请移除两个 capture-range 选项，或改为围绕已有的 NVTX 区间配置采集。`--sample=process-tree` 采集原生 CPU 指令指针采样与调用栈，并隐式启用 `--cpuctxsw=process-tree` 以记录线程调度。`osrt` 追踪记录可能耗时较长或令线程休眠的精选 libc 与 POSIX 运行时调用；`--osrt-threshold=1000` 过滤掉短于 1000 ns（1 μs）的常规系统运行时调用。由于采样是周期性的，短暂间隙内可能没有落入任何采样点。在 Python 3.9 及以上版本中，可添加 `--python-sampling=true` 获取 Python 调用栈，或使用 NVTX/PyTorch 函数区间显式标记框架工作。

如果只需要线程调度信息，可使用 `--sample=none --cpuctxsw=process-tree` 降低采集开销。如果怀疑存在 CUDA 事件依赖，可在单独的诊断报告中启用 `--cuda-event-trace=true` 以关联 `cudaEventRecord` 与 `cudaStreamWaitEvent`。该选项需要 CUDA 用户态驱动 12.8 及以上版本，且可能在本无关联的流之间引入虚假依赖；一旦发现应用行为发生变化，请禁用该选项。

CPU 采样和上下文切换追踪依赖平台支持与系统权限。额外的追踪也会对短时间区间产生扰动，因此应使用第二份报告定位原因，而最终性能仍以无剖析开销的基线为准。排查其他时间线时，应先确认采集范围，再全面检视所有 GPU 核函数、内存拷贝、间隙和重叠情况，然后再将它们与主机端启动或同步 API 关联。采集选项与报告字段说明可分别查阅 [Nsight Systems 用户指南](https://docs.nvidia.com/nsight-systems/UserGuide/index.html)与 [Nsight Systems 分析指南](https://docs.nvidia.com/nsight-systems/AnalysisGuide/index.html)。

## 使用 Nsight Compute 分析单个核函数

先用 Nsight Systems 选定目标核函数，再用 NCU 解释其硬件执行行为。本节首先给出可复用的分析流程，再将其应用于 B200 上的 BF16 GEMM，最后详细说明支撑性的指标与计算方式。

### 如何阅读 NCU 报告

SM（Streaming Multiprocessor，流多处理器）是承载线程块并执行指令的 GPU 计算单元。一个 Warp 包含 32 个线程，是调度器（scheduler）发射指令时的基本选择单位。一个线程块或 Warp 从被分配到某个 SM 起直到执行完毕，都处于驻留（resident）状态。

阅读一份新的 NCU 报告时，按以下顺序展开分析：

| 当前问题 | 首先查看的位置 | 目的 |
|---|---|---|
| 这份报告描述的是哪个核函数？ | 报告顶部的核函数名、设备及 grid/block 信息，加上 Warnings/Errors | 确认过滤条件与采集结果无误 |
| 这次启动是否暴露了足够的整卡级并行度？ | `LaunchStats` 中的 `Grid Size` 与 `Waves Per SM` | 判断网格规模是否提供了充足的整卡级并行度 |
| 每个 SM 同时能驻留多少工作？ | `Occupancy` 中的各项 `Block Limit` 字段及理论/实测占用率 | 量化理论与实测驻留度，并识别是哪些资源限制了理论上限 |
| 应当优先排查硬件的哪个部分？ | `SpeedOfLight` 中的 Compute、Memory 和 DRAM 吞吐量 | 选择计算、访存或调度排查路径 |
| 调度器能否持续找到可发射的指令？ | `Scheduler Statistics` → `Warps Per Scheduler`；当就绪 Warp 很少时，继续查看 `Warp State Statistics` → `Warp State (All Cycles)` | 对比驻留、就绪与已发射 Warp 数；在就绪工作稀缺时检查主要等待状态 |

`Grid Size` 是此次启动提交的线程块数量。`Waves Per SM` 等于网格大小除以整张 GPU 理论上可同时驻留的线程块总数。取值为 1 表示两者相等；3.46 表示网格包含的线程块数是整卡理论驻留容量的 3.46 倍。该比值有助于判断网格是否包含足够多的块来覆盖整张 GPU，但并不记录实际的线程块调度顺序。

每个 `Block Limit` 报告的是：如果仅受寄存器、共享内存、线程数或其他所列资源中的某一项制约，单个 SM 最多能承载多少个线程块。其中最小值决定了理论块上限。理论占用率（Theoretical Occupancy）是由这些上限允许的最大驻留 Warp 数占硬件容量的比例；实测占用率（Achieved Occupancy）则是采集期间观测到的平均活跃 Warp 数占同一硬件容量的比例。这两个指标刻画的是驻留并发度；调度器指标则展示这种并发度是否真正转化为指令发射能力。

在 `SpeedOfLight` 中，Compute 代表最繁忙的 SM 计算路径，Memory 代表最繁忙的访存侧路径，而 DRAM 专门度量外部显存接口。每一项都以各自的可持续峰值作为分母。在 B200 上，HBM 提供外部设备显存，L2 由整卡共享，L1TEX 则是 SM 侧处理内存请求的路径。Memory 数值高说明某条访存侧路径繁忙；DRAM 则表明外部 HBM 接口是否接近饱和。在 `ComputeWorkloadAnalysis` 中，活跃周期（active cycles）反映流水线何时仍有在途工作，而 `Issue Slots Busy` 报告调度器的发射槽位被利用了多少比例。

`SchedulerStats` 区分了若干种 Warp 状态。活跃 Warp（active warp）指已驻留且尚未结束的 Warp；就绪 Warp（eligible warp）指下一条指令已解码、依赖已满足且所需执行单元空闲的 Warp；已发射 Warp（issued warp）指在当前周期内实际发射了一条指令的 Warp。在确认目标启动并检查完网格、驻留度和 `SpeedOfLight` 之后，按如下规则选择下一批指标：

- **Compute 更接近其峰值：** 在 `ComputeWorkloadAnalysis` 中打开 `Pipe Utilization (Elapsed Cycles)` → `Pipe Utilization (% of elapsed cycles)`，找出活跃周期占比最高的计算路径。然后查看同一章节摘要中的 `Issue Slots Busy`。如果某条路径持续保持工作而大多数发射槽却处于空闲状态，则继续查看 `Scheduler Statistics` → `Warps Per Scheduler` 来解释为何指令发射率偏低。
- **Memory 更接近其峰值：** 采集 `MemoryWorkloadAnalysis`、`MemoryWorkloadAnalysis_Chart` 和 `MemoryWorkloadAnalysis_Tables`。首先在 `Memory Workload Analysis Chart` → `Memory Chart` 中沿 DRAM、L2 和 L1/TEX 追踪数据路径，再于 `Memory Workload Analysis Tables` → `Memory Tables` 中读取吞吐量、读写字节数、命中率以及共享内存和本地内存字段。若 DRAM 也接近峰值，优先排查外部 HBM 流量；若 DRAM 较低，则将注意力转向 L2、L1/TEX、共享内存或本地内存。本地内存（local memory）是每线程私有地址空间，其物理流量会经过 L1/L2 缓存和外部设备显存。
- **Compute 和 Memory 均偏低：** 结合网格大小与波次数（waves）判断此次启动是否提供了足够的线程块来覆盖 GPU。若不足，检查 grid、block 和 cluster 配置，或将工作拆分为更多线程块；若充足，则检查 `SchedulerStats`。如果存在活跃 Warp 但就绪 Warp 稀缺，借助 `WarpStateStats` 查看它们是在等待数据、同步还是其他依赖。
- **Compute 和 Memory 均偏高：** 同时展开两侧分析，在计算侧和访存侧各锁定一个具体瓶颈候选，每次只改变一个因素以确定哪一项真正影响核函数耗时。

`MemoryWorkloadAnalysis` 汇总了整个核函数在 DRAM、L2、L1TEX 及其他访存路径上的流量与缓存表现。随后，`SourceCounters` 将采样的停顿与指令活动映射到 SASS（GPU 机器指令）或源代码位置，以帮助追溯特定的加载依赖。

请结合当前 GPU 型号和具体工作负载来解读“高”与“低”，并且仅比较同一份报告中的数值。一旦证据指向某项具体的代码修改，并能据此预测相关指标与延迟的变化方向，本轮剖析就产出了可验证的假设；如果范围仍然过宽，则沿上述对应路径继续采集下一章节。

### 实战示例：B200 上的 BF16 GEMM

#### 1. 采集第一份 `basic` 报告

继续使用脚本的 `--profile-once` 模式。应用在采集范围内先提交一次 GEMM，再提交一次 ReLU；NCU 等待采集范围启动后仅剖析该 GEMM：

```bash
mkdir -p reports
ncu \
  --config-file off \
  --profile-from-start off \
  --kernel-name 'regex:.*nvjet_sm100.*' \
  --launch-count 1 \
  --set basic \
  --replay-mode kernel \
  --cache-control all \
  --clock-control boost \
  --pipeline-boost-state stable \
  --export reports/bf16-gemm-basic \
  --force-overwrite \
  python appendix/nsys_example.py \
    --size 4096 \
    --warmup-calls 500 \
    --profile-once
```

关键选项控制采集范围、目标核函数、指标集以及采集条件：

- `--profile-from-start off` 让 NCU 等到脚本调用 `cudaProfilerStart()` 后再开始采集。
- `--kernel-name` 在该范围内匹配名称包含 `nvjet_sm100` 的核函数，`--launch-count 1` 为首个匹配的启动生成报告。该正则表达式取自前文的时间线，分析自己的程序时请替换为实际核函数名。
- `--set basic` 采集本轮第一遍排查所需的启动统计、占用率和高层吞吐量章节。
- `--replay-mode kernel` 允许 NCU 在采集硬件计数器期间重放选定的 GEMM。`--cache-control all` 在重放前清空可控缓存，其余选项控制采集期间的时钟频率与流水线加速状态。此处适合使用核函数级重放，因为该 GEMM 可独立重放；而存在跨核函数依赖或并发的工作负载，则需要选择能够保留所需应用状态或区间状态的重放模式。

这里的“一次 GEMM”是指应用提交的一次启动；NCU 内部仍可能多次重放该 GEMM 以收集全部请求的硬件计数器。500 次预热调用留在采集范围之外，避免了初始化和延迟加载工作被计入；但 NCU 的缓存控制会改变原本的热缓存条件。

在 GUI 中打开报告：

```bash
ncu-ui reports/bf16-gemm-basic.ncu-rep
```

若无 GUI，可在终端打印 Details 页面：

```bash
ncu --import reports/bf16-gemm-basic.ncu-rep \
    --page details \
    --print-details all \
    --print-metric-name label-name
```

其他过滤与采集选项请参阅 [Nsight Compute CLI 文档](https://docs.nvidia.com/nsight-compute/NsightComputeCli/)。如果 NCU 报告 `ERR_NVGPUCTRPERM`，请参照 NVIDIA 的[计数器权限指引](https://developer.nvidia.com/nvidia-development-tools-solutions-err-nvgpuctrperm-nsightcompute)或联系系统管理员开启权限。

#### 2. 利用 `basic` 报告决定下一步排查方向

首先核对报告顶部的设备、核函数名、grid/block 维度以及警告信息。确认与预期启动一致后，根据以下三项观察决定下一步排查内容：

| `basic` 报告中的观察 | 本例中的下一步动作 |
|---|---|
| `Grid Size = 512 blocks`；`Waves Per SM = 3.46` | 网格提供了足够多的线程块以覆盖全部 SM；接下来检查每个 SM 上能驻留多少工作 |
| 寄存器与共享内存的 `Block Limit` 均为 1；理论/实测占用率为 12.50%/8.97% | 每个 SM 理论上最多驻留 8 个 Warp，而观测均值更低；借助调度器指标检查指令就绪情况 |
| Compute 77.74%、Memory 38.71%、DRAM 12.88% | Compute 最接近自身峰值，因此优先展开计算侧；整卡汇总 HBM 吞吐量仍有充裕余量 |

首先看 `Waves Per SM`。当前资源限制仅允许每个 SM 驻留 1 个线程块，而这块 B200 拥有 148 个 SM，因此整卡理论驻留容量为 148 个线程块。网格包含 512 个线程块，$512 / 148 = 3.46$：其块数量是理论容量的 3.46 倍。这一计算仅用于解释 NCU 报告的容量比值；由于本例使用了线程块簇（thread-block cluster），应以 NCU 报告的 `Waves Per SM = 3.46` 为权威值。该比值确认网格包含足够多的线程块来覆盖整张设备。

接着看占用率。单个 B200 SM 最多容纳 2,048 个线程，按每 Warp 32 线程折算，硬件上限为 64 个 Warp。本次启动配置每个 SM 最多容纳一个 256 线程的块，即 8 个驻留 Warp，因此理论占用率为 $8 / 64 = 12.50\%$。也就是说，此次启动最多只能利用硬件 Warp 驻留容量的 12.50%。`Achieved Occupancy = 8.97%` 是采集期间观测到的平均活跃 Warp 数占同一容量的比例，低于 12.50% 的理论上限。理论值表明单个 SM 上的所有调度器合计最多拥有 8 个驻留 Warp；随后的 `SchedulerStats` 将进一步给出分配给每个调度器的 Warp 中平均有多少处于就绪状态。

最后比较吞吐量。Compute 比 Memory 更接近自身峰值，因此先排查计算侧。需要注意的是，`compute-bound`（计算受限）是一个更强的论断——它意味着进一步加速最终受制于计算单元的吞吐极限。`basic` 报告仅仅指明了排查起点。后续报告将表明，发射机会极少被利用，且绝大多数调度周期都没有就绪（eligible）Warp；如果此时就将该核函数草率归类为 `compute-bound`，反而会掩盖这一关键线索。

综上所述，网格足以覆盖整张设备，但每个 SM 最多只能驻留 8 个 Warp，且计算侧最接近峰值。下一份报告将展开计算流水线并采集调度器指标。

#### 3. 沿计算路径采集后续指标

以下命令在一次运行中同时采集三个章节。请按 `ComputeWorkloadAnalysis` → `SchedulerStats` → `WarpStateStats` 的顺序阅读。面对新核函数时，应在读完前一章节后再决定是否添加下一章节。

```bash
ncu \
  --config-file off \
  --profile-from-start off \
  --kernel-name 'regex:.*nvjet_sm100.*' \
  --launch-count 1 \
  --section ComputeWorkloadAnalysis \
  --section SchedulerStats \
  --section WarpStateStats \
  --replay-mode kernel \
  --cache-control all \
  --clock-control boost \
  --pipeline-boost-state stable \
  --export reports/bf16-gemm-followup \
  --force-overwrite \
  python appendix/nsys_example.py \
    --size 4096 \
    --warmup-calls 500 \
    --profile-once
```

这是一次独立的 NCU 运行。不同报告之间的百分比可能略有差异——例如 77.74% 变为 78.39%——这并不意味着性能发生了变化。前一份 `basic` 报告负责选定排查路径，而这份后续报告则在同一轮采集中综合计算、调度器和 Warp 状态指标，以进一步缩小问题范围。

#### 4. 按顺序解读三个章节

首先查看 `ComputeWorkloadAnalysis` → `Pipe Utilization (Elapsed Cycles)` → `Pipe Utilization (% of elapsed cycles)`。这是活跃周期视图。`Tensor (FP)` 是浮点张量计算路径；`TMEM (Tensor Memory)` 是服务于张量运算的片上内存路径，它既不同于外部 HBM/DRAM，也不同于异步数据搬运引擎 TMA。这些路径在约 78% 的时钟周期内保持活跃，但同一章节的摘要报告 `Issue Slots Busy = 3.20%`。一条多周期操作只需发射一次即可让流水线持续活跃多个周期，因此高活跃周期利用率可以与低指令发射率并存。

接下来打开 `Scheduler Statistics` → `Warps Per Scheduler`，查看调度器为何如此罕见地发射新指令。每个调度器平均有 1.44 个尚未结束的活跃 Warp，但只有 0.04 个就绪（eligible）Warp——注意 0.04 是平均 Warp 数量，而不是 4%。`No Eligible` 的分母仅包含该调度器所在 SM 子分区至少有一个在途 Warp 的周期；96.11% 意味着在这些周期中有 96.11% 找不到任何就绪 Warp。这正好解释了低至 3.20% 的发射率：SM 上确实驻留着工作，但绝大多数时间里没有任何 Warp 做好了继续执行的准备。

最后打开 `Warp State Statistics` → `Warp State (All Cycles)`，查看这些 Warp 在等待什么。单个 Warp 在某一状态下停留一个时钟周期计为 1 个 warp-cycle。平均每发射一条 Warp 指令对应 37.00 个 warp-cycles，其中 32.11 个（约 87%）归因于 `Long Scoreboard`。这里的 87% 是按已发射 Warp 指令数归一化后的 Warp 状态周期占比，而非核函数执行时间的占比。记分板（scoreboard）是记录先前操作结果是否就绪的硬件依赖表；`Long Scoreboard` 表示下一条指令仍在等待由 L1TEX 处理的内存操作。L1TEX 是 SM 侧承接全局内存、本地内存、表面内存和纹理内存请求的路径，所请求的数据最终可能来自 L1、L2 或 DRAM，因此仅靠该字段无法确定是哪一级存储满足了请求。`MemoryWorkloadAnalysis` 刻画整个核函数的汇总 L1、L2 和 DRAM 行为；而要将排查聚焦到具体的加载指令，则需借助 `SourceCounters` 中的 SASS/源码视图。

三个章节串联起来呈现了完整的故事：

```text
Tensor/TMEM paths are often active
→ the scheduler issues few new instructions
→ most cycles have no eligible (ready) warp
→ Long Scoreboard is the largest wait category
```

首先应从与 L1TEX 有关的数据依赖入手。每个 SM 最多只能驻留 8 个 Warp，导致当某个 Warp 等待数据时，可供切换运行的独立 Warp 数量偏少。前文 `basic` 报告中的 `DRAM Throughput = 12.88%` 表明整卡汇总的 HBM 带宽远未饱和，但单个请求依然可能穿透到 DRAM 并承受高延迟。应先排查数据依赖问题，再观察 Tensor Core 吞吐量是否成为下一个瓶颈。由于本例中的 `nvjet` GEMM 是算法库实现，下一份报告可采集 `MemoryWorkloadAnalysis`，对比整个核函数汇总的 L1、L2 与 DRAM 流量、吞吐量和缓存表现。

对于你可以自主修改的核函数，这份报告指向两个可分别验证的方向：

- **增加驻留 Warp 数：** 调整分块（tile）、线程块规模或资源占用，使每个 SM 能驻留更多工作。
- **缩短数据依赖等待：** 保持驻留度不变，将加载或预取（prefetch）提前，或缩短依赖链。

后文“通过代码修改验证假设”一节将给出具体的修改方法与验证步骤。

### 指标计算方式、单位与边界说明

前文的主流程已经确立了阅读顺序以及对该核函数的结论。以下各小节作为参考手册，梳理完整的字段列表、计算方式、单位和容易误读的边界；在分析其他核函数时可按需查阅。

#### `LaunchStats` 与 `Occupancy`

本例用到的 `LaunchStats` 字段如下：

| 字段 | 本报告数值 |
|---|---:|
| `Grid Size` | 512 blocks |
| `Block Size` | 256 threads |
| `Cluster Size` | 4 blocks |
| `Waves Per SM` | 3.46 |

- `Block Size = 256` 表示每个线程块包含 256 个线程，即 8 个 Warp。该数值将用于下文的占用率计算。
- `Cluster Size = 4` 将每 4 个线程块编组为一个线程块簇（thread-block cluster），全网格共 128 个簇。簇内各线程块依据硬件支持的布局协同调度。
- 对于包括本例在内的簇启动（cluster launch），请以 NCU 报告的 `Waves Per SM` 为准；如需以编程方式计算驻留簇数，可使用 `cudaOccupancyMaxActiveClusters`。

每个线程块的资源用量显示在 `LaunchStats` 中：

| 字段 | 本报告数值 |
|---|---:|
| `Registers Per Thread` | 255 |
| `Dynamic Shared Memory Per Block` | 213.28 KB |

`Occupancy` 章节给出了在这些资源约束下允许的驻留度：

| 字段 | 本报告数值 |
|---|---:|
| `Block Limit Registers` | 1 block / SM |
| `Block Limit Shared Mem` | 1 block / SM |
| `Theoretical Occupancy` | 12.50% |
| `Achieved Occupancy` | 8.97% |

线程块一旦驻留，SM 就会为其预留所需的寄存器和共享内存。[NVIDIA Blackwell 调优指南](https://docs.nvidia.com/cuda/blackwell-tuning-guide/index.html#occupancy)指出，每个 B200 SM 拥有 65,536 个 32 位寄存器、228 KB 共享内存，以及最多 2,048 个驻留线程。

- `Registers Per Thread = 255`。对于 256 线程的块，单个块大约需要 $255 \times 256 = 65{,}280$ 个寄存器，几乎耗尽整个寄存器文件；两个块需要 130,560 个寄存器，超出 65,536 的上限。
- `Dynamic Shared Memory Per Block = 213.28 KB`。单个块已经占用了 228 KB 可用空间中的绝大部分；两个块至少需要 426.56 KB，无法共同驻留。
- `Block Limit Registers = 1` 与 `Block Limit Shared Mem = 1` 正是这两项资源核算的结果。两项资源中的任意一项单独来看都只允许每个 SM 驻留 1 个线程块。NCU 的精确计算还会计入分配粒度以及驱动预留的共享内存。
- `Achieved Occupancy = 8.97%` 是采集期间观测到的平均活跃 Warp 占比，并非“核函数峰值性能的百分比”。它低于 12.50%，说明执行过程中并未全程维持理论驻留上限。这两个百分比衡量的都是驻留度，而不是接近峰值性能的程度。

#### `SpeedOfLight` 的分母与 `Duration`

`SpeedOfLight` 章节报告以下四个字段：

| 字段 | 本报告数值 |
|---|---:|
| `Duration` | 95.30 μs |
| `Compute (SM) Throughput` | 77.74% |
| `Memory Throughput` | 38.71% |
| `DRAM Throughput` | 12.88% |

`Duration` 仅应在产生它的那一次剖析运行内部解读。本次 NCU 采集报告为 95.30 μs，而另一份独立的 Nsight Systems 采集报告为 92.608 μs。对比不同实现时，必须使用无剖析开销的 CUDA 事件基线。NCU 还会控制时钟频率、清空缓存，并可能重放或串行化核函数；详见 [Nsight Compute 工作负载时长指南](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#workload-durations)。

这三个吞吐量百分比各自使用独立的硬件峰值作为分母，既不能相加，也不代表执行时间的占比。[Nsight Compute 剖析指南](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#metrics-structure)定义了吞吐量指标及其构成项。

#### 计算流水线、调度器与 Warp 状态

##### `Compute Throughput Breakdown` 字段

报告位置为 `SpeedOfLight` → `GPU Throughput Breakdown` → `Compute Throughput Breakdown`：

| 字段 | 本报告数值 |
|---|---:|
| `SM: Mem Tensor Cycles Active` | 77.74% |
| `SM: Pipe Tc Cycles Active` | 77.48% |
| `SM: Pipe Tensor Cycles Active` | 77.42% |
| `SM: Pipe Alu Cycles Active` | 1.36% |
| `SM: Pipe Tma Cycles Active` | 1.10% |
| `SM: Pipe Fma Cycles Active` | 0.61% |

- `Mem Tensor` 是与 Blackwell 张量内存（Tensor Memory）相关的片上路径。外部数据存储在 DRAM/HBM 中，而 TMA 负责异步多维搬运——这三个名称指代截然不同的硬件路径。在 77.74% 的占比下，`Mem Tensor` 是本报告中利用率最高的计算侧路径。
- `Pipe Tc` 与 `Pipe Tensor` 是 NCU 中两个不同的流水线计数器。两者都接近 77%，符合 BF16 GEMM 执行大量 Tensor Core MMA 计算的特征。它们可能统计了存在重叠的硬件活动，因此应分别解读，相加会导致重复计数。
- `Pipe Alu` 主要对应常规整数与逻辑运算，`Pipe Fma` 覆盖普通 FP32 算术以及部分整数乘加运算。两者分别仅为 1.36% 和 0.61%，表明该 GEMM 远未逼近这两条路径的峰值。
- `Pipe Tma` 对应张量内存加速器（Tensor Memory Accelerator）的异步数据搬运路径。1.10% 的数值说明 TMA 远未达到自身峰值。数据供给还涉及 TMEM、缓存、共享内存以及依赖延迟，这些均由其他指标刻画。

##### `Pipe Utilization` 的两种分母

`ComputeWorkloadAnalysis` 摘要报告 `Issue Slots Busy = 3.20%`。报告将两个视图分别标注为 `Pipe Utilization (% of elapsed cycles)` 与 `Pipe Utilization (% of peak instructions executed over elapsed cycles)`。

将每条流水线放在同一行中便于对照：

| 流水线字段 | 活跃周期视图 | 指令速率视图 |
|---|---:|---:|
| `TMEM (Tensor Memory)` | 78.39% | 0.04% |
| `TC` | 78.12% | 0.38% |
| `Tensor (FP)` | 78.07% | 0.61% |

两个视图采用不同的分母：前者报告流水线的活跃周期占比，后者报告相对于峰值的指令执行速率。两者的数值不能相加或相减。

##### 完整的 `SchedulerStats` 字段

报告位置为 `Scheduler Statistics` → `Warps Per Scheduler`：

| 字段 | 本报告数值 |
|---|---:|
| `GPU Maximum Warps Per Scheduler` | 16 |
| `Theoretical Warps Per Scheduler` | 2.00 |
| `Active Warps Per Scheduler` | 1.44 |
| `Eligible Warps Per Scheduler` | 0.04 |
| `Issued Warp Per Scheduler` | 0.04 |

同一章节的摘要同时报告 `No Eligible = 96.11%`。

`GPU Maximum = 16` 是单个调度器的硬件容量。`Theoretical = 2.00` 来自本核函数每 SM 最多 8 个驻留 Warp 均分给 4 个调度器。

##### `WarpStateStats` 的归一化口径

单个 Warp 在某一状态下度过 1 个周期贡献 1 个 warp-cycle；4 个 Warp 在同一周期处于该状态则贡献 4 个 warp-cycles。NCU 随后将这些周期除以已发射 Warp 指令总数进行归一化。下表第一项来自报告摘要，第二项来自 `Warp State (All Cycles)`：

| 字段 | 本报告数值 |
|---|---:|
| `Warp Cycles Per Issued Instruction` | 37.00 warp-cycles / issued instruction |
| `Stall Long Scoreboard` | 32.11 warp-cycles / issued instruction |

报告显示每发射一条 Warp 指令平均对应 37.00 个 warp-cycles，其中 32.11 个（约 86.8%）归属 `Long Scoreboard`。这些数值在所有 Warp 上做了汇总归一化，单位为 warp-cycles / issued instruction，与调度器的平均发射率使用不同的量纲。

NCU 规则旁显示的 `Est. Speedup` 是基于模型估算的该规则可能带来的工作负载耗时缩减幅度。应将其用于排查优先级排序；只有对修改后的核函数做基准测试，才能确立真实加速比。

##### 其他常见 Warp 状态

| Warp 状态 | 直接含义 | 下一步排查重点 |
|---|---|---|
| `Short Scoreboard` | 通常在等待共享内存或其他片上单元产出结果 | 检查共享内存访问及对应的源代码 |
| `Barrier` | 等待其他 Warp 到达同步点 | 比较分配给不同 Warp 的工作量及其到达同步点的时机 |
| `Not Selected` | 当前 Warp 已就绪，但本周期调度器选择了其他 Warp | 检查是否有大量就绪 Warp 在竞争发射机会 |

#### 使用 `SourceCounters` 将指标关联到 SASS 与源码

`WarpStateStats` 汇总了整个核函数的等待状态；`SourceCounters` 则将停顿采样与执行计数并排标注在单条 SASS 指令旁，从而缩小排查范围。随后在 Source 页面即可看出等待集中在哪些位置。如果二进制文件包含行号信息且 NCU 能找到源文件，这些指令还会进一步关联到 CUDA 源码行。其数据源自对 Warp 停顿原因的周期性采样，结合指令计数与部分访存指标。

由于 `nvjet` GEMM 是算法库实现，本教程无法访问其 CUDA 源码，但 SASS 视图仍然可用。复用之前的过滤与采集条件：

```bash
ncu \
  --config-file off \
  --profile-from-start off \
  --kernel-name 'regex:.*nvjet_sm100.*' \
  --launch-count 1 \
  --section SourceCounters \
  --replay-mode kernel \
  --cache-control all \
  --clock-control boost \
  --pipeline-boost-state stable \
  --export reports/bf16-gemm-source \
  --force-overwrite \
  python appendix/nsys_example.py \
    --size 4096 \
    --warmup-calls 500 \
    --profile-once
```

在 GUI 的 Source 页面选择 SASS，或在终端打印同一视图：

```bash
ncu --import reports/bf16-gemm-source.ncu-rep \
    --page source \
    --print-source sass
```

优先关注 `Warp Stall Sampling (Not-issued Samples)` 和 `Instructions Executed`。前者统计 Warp 调度器未发射指令时的采样观测次数，后者统计对应 SASS 指令按 Warp 计的执行次数。如果 `WarpStateStats` 由 `Long Scoreboard` 主导，且相应采样聚集在某条特定的加载指令附近，该指令便成为重点排查对象。这些数值来自周期性采样，用于定位热点位置；而要判断数据究竟来自 L1、L2 还是 DRAM，仍需结合 `MemoryWorkloadAnalysis` 中的全核函数证据以及代码的访存模式。

对于由你自己编译的 TIRx 核函数，还可以将 SASS 关联到生成的 CUDA 源码。首先选择 NVCC、保留生成的源码并启用行号信息：

```bash
export TVM_CUDA_COMPILE_MODE=nvcc
export TVM_KERNEL_DUMP="$PWD/reports/tvm-kernels"
mkdir -p "$TVM_KERNEL_DUMP"
```

设置环境变量后，在新进程中重新运行工作负载，使目标核函数在这些配置下重新编译。下面的模板用于采集报告，请将 `YOUR_KERNEL_NAME` 和最后一行的程序路径替换为实际值：

```bash
ncu \
  --config-file off \
  --kernel-name 'regex:.*YOUR_KERNEL_NAME.*' \
  --launch-count 1 \
  --section SourceCounters \
  --replay-mode kernel \
  --cache-control all \
  --clock-control boost \
  --pipeline-boost-state stable \
  --import-source yes \
  --source-folders "$TVM_KERNEL_DUMP" \
  --export reports/tirx-source \
  --force-overwrite \
  python path/to/your_workload.py
```

打开 `ncu-ui reports/tirx-source.ncu-rep`，并在 Source 页面使用 CUDA/SASS 联动视图。等效的终端命令是 `ncu --import reports/tirx-source.ncu-rep --page source --print-source cuda,sass`。若 `executable` 是你的 TIRx 编译产物，调用 `executable.mod.imports[0].inspect_source("cuda")` 可打印生成的源码供人工检查。NCU 的逐行关联依赖于此次重编译时嵌入二进制文件中的行号信息。

#### 通过代码修改验证假设

由于本例调用的是库函数 `torch.mm`，此处无法直接修改核函数实现。下面给出针对自定义 TIRx 核函数或其他 DSL 核函数的具体修改方案与验证步骤。

为了验证“核函数驻留 Warp 过少、不足以隐藏 L1TEX 延迟”这一假设，可调整分块（tile）、线程块或流水线级数（pipeline stages），以降低 `Registers Per Thread` 和 `Dynamic Shared Memory Per Block`，然后重新检查两项块上限。只有当 `Block Limit Registers` 和 `Block Limit Shared Mem` **同时**从 1 提升到至少 2 时，第二个线程块才可能驻留；仅改善其中一项是不够的。降低寄存器用量可能导致溢出（spill）到本地内存，而削减共享内存用量可能降低数据复用。此外，还应确认其他所有块上限也至少为 2，再检查 NCU 重新计算的理论活跃块数与占用率。最终通过延迟测量判断这一权衡在整体上是否有利。

在另一项独立实验中，保持驻留度不变，同时将加载或预取提前，或缩短依赖链。如果 `Long Scoreboard` 与延迟同步下降，就支持了“Warp 花在等待数据上的时间减少”这一解释。由于该指标是按已发射指令数归一化的，仅凭该数值下降本身并不能证明获得了加速。每次只改变一个关键因素，然后检查以下三项：

1. **正确性：** 在相同输入上、使用相同的参考实现和误差容限比对修改前后的输出。当前脚本已在计时或采集前执行 FP32 参考检查；替换为你自己的实现后，请继续沿用同一参考实现和容限。
2. **预测指标：** 重新采集相同的 NCU 章节，检查与预测直接相关的指标：对于驻留度实验，查看理论/活跃 Warp 以及就绪/已发射 Warp；对于依赖链实验，查看 `Long Scoreboard`。占用率提升说明驻留度实验达成了资源目标，而下一步检查将确定这一改动是否真正改善了延迟。
3. **实际延迟：** 关闭 Proton、Nsight Systems 和 NCU。使用与最初完全相同的形状、数据类型、输入策略、预热、CUDA 事件边界和样本数测量修改前后的两种实现。

```bash
python appendix/nsys_example.py \
  --size 4096 \
  --warmup-calls 500 \
  --event-samples 20
```

对比修改前后无剖析开销的中位数，并同时检视样本波动。如果正确性检查通过、指标按预期方向变化且 CUDA 事件时间稳定缩短，则假设得到支持。如果 NCU 指标如预期改善但延迟未下降，请排查是否出现了新的瓶颈，或者原先的假设并不完整。

## 使用 IKET 观测 DSL 核函数内部的执行阶段

IKET（In-Kernel Event Tracing，核内事件追踪）能够为 Warp 特化（warp-specialized）的 TIRx 核函数构建内部时间线。Nsight Systems 展示整个核函数的起止边界，NCU 汇总整个启动过程的硬件指标，而 IKET 则记录每个 Warp 角色在标记区间（如生产者、等待与消费者）内的活跃时段。

### 运行完整示例

TVM 0.26 使用 `cutlass-4.6.0` IKET 配置档，该配置档将剖析依赖锁定在特定版本。对于本章使用的 CUDA 13 环境，请安装匹配的依赖并确认 `run-iket` 可用：

```bash
python -m pip install \
  'nvidia-cutlass-dsl[cu13]==4.6.0' \
  'nvidia-cuda-nvdisasm==13.3.73' \
  'nvidia-cuda-nvrtc==13.2.78'
run-iket --help
```

下面的完整脚本对应 `appendix/iket_example.py`。单个 CTA 包含两个 Warp：Warp 0 将 256 个元素从全局内存搬运到共享内存，两个 Warp 在 CTA 屏障处会合，随后 Warp 1 读取共享内存、计算结果并写回输出。三对 `range_push()` / `range_pop()` 分别标记了生产者、等待和消费者区间：

```python
"""Minimal TIRx workload with IKET ranges for two warp roles."""

from pathlib import Path

import numpy as np

import tvm_tirx
from tvm_tirx.script import tirx as T
from tvm_tirx.backend.cuda import iket


N = 256
ELEMS_PER_LANE = 8


@T.function
def warp_role_example(inp: T.Tensor((N,), "float32"), out: T.Tensor((N,), "float32")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=(1,), block=64))
    profiler = iket.IketProfiler()
    warp_id = T.cuda.warp_id()
    lane = T.cuda.lane_id()
    shared = T.alloc_shared((N,), "float32")

    profiler.mark("kernel_start", warp_id)
    if warp_id == 0:
        profiler.range_push("producer_load")
        for i in T.serial(ELEMS_PER_LANE):
            index = i * 32 + lane
            shared[index] = inp[index]
        profiler.range_pop()

    profiler.range_push("wait_for_data")
    T.cuda.cta_sync()
    profiler.range_pop()

    if warp_id == 1:
        profiler.range_push("consumer_compute")
        for i in T.serial(ELEMS_PER_LANE):
            index = i * 32 + lane
            out[index] = shared[index] * T.float32(2) + T.float32(1)
        profiler.range_pop()


def profile_workload():
    target = tvm_tirx.target.Target({"kind": "cuda", "arch": "sm_100a"})
    executable = tvm_tirx.tirx.compile(warp_role_example, target=target)
    module = executable.jit()

    input_numpy = np.arange(N, dtype=np.float32)
    inp = tvm_tirx.runtime.tensor(input_numpy, device=tvm_tirx.cuda())
    out = tvm_tirx.runtime.empty((N,), "float32", device=tvm_tirx.cuda())
    module.main(inp, out)
    tvm_tirx.cuda().sync()

    expected = input_numpy * 2 + 1
    np.testing.assert_array_equal(out.numpy(), expected)


def main():
    result = iket.run(
        profile_workload,
        output_dir=Path("reports/iket-warp-roles"),
        postprocess="all",
        clobber=True,
        timeout=600.0,
    )
    print(f"IKET output directory: {result.output_dir}")
    for path in (*result.json_traces, *result.perfetto_traces, *result.html_reports):
        print(f"IKET artifact: {path}")


if __name__ == "__main__":
    main()
```

在 B200 上直接运行：

```bash
python appendix/iket_example.py
```

`iket.run` 会在 IKET 采集进程中重启当前脚本并调用 `profile_workload()`。将 `tvm_tirx.tirx.compile()` 和 `.jit()` 放在该函数内部，可以确保核函数在 IKET 记录处于激活状态时完成编译和加载。脚本同时验证输出等于 `input * 2 + 1`。

当设置 `postprocess="all"` 时，`iket.run` 会在 `reports/iket-warp-roles` 目录下生成 JSON、`*.pftrace` 以及 HTML 产物。在 Perfetto 中加载 `*.pftrace` 文件，即可查看 `producer_load`、`wait_for_data` 和 `consumer_compute`。通常 Warp 1 会比 Warp 0 更早到达屏障，因此其 `wait_for_data` 区间更长。若在 H100 上运行，可将脚本中的 `sm_100a` 修改为 `sm_90a`。

### 为你自己的核函数添加 IKET 标注

在 `Function` 内部创建 `IketProfiler` 实例。瞬时事件使用 `mark()`，阶段区间则围绕目标代码块使用成对匹配的 `range_push()` / `range_pop()` 或 `range_start()` / `range_end()`。务必保证沿每个 Warp 可能经过的任意控制流路径，IKET 区间都保持成对平衡。像示例中用 `wait_for_data` 所做的那样，应显式标注等待阶段。

请将编译与首次 JIT 加载保留在传给 `iket.run` 的函数内部。IKET 支持 Hopper 及更新架构，并会按锁定配置档校验 CUTLASS DSL 包、NVRTC、`nvdisasm` 及相关二进制工具的版本。IKET 插入的记录代码会改变生成的核函数并引入额外开销，因此 IKET 轨迹仅应用于分析阶段划分与 Warp 角色协作；正式报告延迟时，仍须使用未插桩的 CUDA 事件基准测试。完整 API 与轨迹选项请参阅 [`python/tvm/backend/cuda/iket.py`](https://github.com/apache/tvm/blob/v0.26.0/python/tvm/backend/cuda/iket.py) 及 [NVIDIA IKET 指南](https://github.com/NVIDIA/cutlass/blob/v4.6.0/media/docs/pythonDSL/cute_dsl_general/iket_profiling.rst)。
