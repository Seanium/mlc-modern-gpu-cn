GPU 核函数性能工程的核心纪律在于把两个本质不同的问题彻底拆开：**算子实际跑得有多快**（基准测量，Benchmarking）与**时间究竟消耗在哪条硬件路径或等待链上**（性能诊断，Profiling）。本精学指南系统梳理全栈性能观测体系，并重点展开**时钟锁定与热漂移控制**、**L2 缓存冲刷机制**、**CUPTI 与 CUDA Events 计时方差根源**，以及 **Nsight Compute SOL / Stall 微架构诊断核查清单**，帮助读者建立可复现、可证伪的定量优化闭环。

## 一、观测栈全景：测量与诊断的层次划分

一次 Python 算子调用在底层可能触发多个 CUDA 核函数、隐式类型转换、显存拷贝与流同步。切忌混用“测延迟的工具”和“查瓶颈的工具”——性能分析器（Profiler）注入的采样、重放与缓存控制必然会扰动真实延迟。

```text
观测层级                 代表工具                   时间尺度与粒度              核心职责
────────────────────────────────────────────────────────────────────────────────────────────
[L0 端到端调用层]  同步挂钟计时器 (perf_counter)   微秒~毫秒 / Python→GPU完成   测单次调用端到端延迟
[L1 设备流计时层]  CUDA Events / bench(event)      微秒级 / GPU Stream区间      测无剖析开销的黄金基线
[L2 核函数聚合层]  Proton (CUPTI Activity)         微秒级 / 跨调用核函数汇总    按累计耗时筛选最贵核函数
[L3 系统时间线层]  Nsight Systems (nsys)           纳秒~毫秒 / CPU+多流时间线   查核间间隙、队列与重叠
[L4 微架构反演层]  Nsight Compute (ncu)            单核重放 / SM硬件计数器      查SOL、占用率、发射与停顿
[L5 核内角色层]    IKET (In-Kernel Event Tracing)  时钟周期级 / 单CTA内Warp角色 查Warp特化阶段等待与重叠
```

| 工具 | 回答的核心工程问题 | 是否适合做最终性能基准？ |
|---|---|---|
| CUDA 事件（CUDA events） | 在指定 GPU 流（stream）上，被测区间经过了多少设备时间？ | **适合**（测量设备侧纯执行与流内间隙） |
| 同步挂钟计时器 | 从发起主机端 Python 调用到全部 GPU 工作完成经过了多少挂钟时间？ | **适合**（测量单次端到端调用延迟） |
| Proton（Triton 内置） | 启动了哪些核函数、各自调用几次、谁的累计耗时最大？ | 仅用于同报告内排序，不替代无剖析基线 |
| Nsight Systems (`nsys`) | 主机 API、多流并发、内存拷贝、核函数与通信如何排布与重叠？ | 否（追踪会引入观测扰动） |
| Nsight Compute (`ncu`) | 单个核函数在 SM 内部的资源占用、流水线利用率与停顿根因是什么？ | **绝对不适合**（重放、刷缓存、串行化） |
| IKET（可选） | 核函数内部各标记阶段何时执行，Warp 角色在哪里等待或重叠？ | **绝对不适合**（核内插桩改变指令流） |

### 计时前的硬性前置：正确性预检与边界契约

性能对比只有在**输出数值等价**且**工作边界完全一致**的前提下才有意义：

1. **高精度参考基准**：在 CUDA 上验证低精度 GEMM（FP16/BF16）时，先设置 `torch.set_float32_matmul_precision("highest")`，阻止 PyTorch 内部将 FP32 矩阵乘降级为 TF32，随后计算 `torch.mm(a.float(), b.float()).to(actual.dtype)` 并通过 `torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)` 校验。其逐元素判定条件为：
   $$|\text{actual} - \text{expected}| \le \text{atol} + \text{rtol} \cdot |\text{expected}|$$
   其中 `1e-2` 只是起步参考（如 BF16 7-bit 尾数在大 $K$ 累加时往往需适当放宽至 `rtol=2e-2`），同一组实验必须锁定同一参考与容限。
2. **原地（In-Place）状态重置不变式**：若核函数会向输出累加或原地改写输入，每次正确性校验前必须恢复初始状态；在基准测试中，如果状态重置发生在计时函数内部，其开销即计入该算子边界。
3. **三类计时边界的严格区分**（以 `BF16 GEMM + ReLU` 为例）：
   - **单核 GPU 流边界**：CUDA Events 仅包裹 `torch.mm` → 仅测 GEMM。
   - **完整算子 GPU 流边界**：CUDA Events 包裹完整 `run()` → 测 GEMM + ReLU + 核间流间隙。
   - **端到端单次调用边界**：`perf_counter()` + 前后 `torch.cuda.synchronize()` → 测 Python 调度 + CUDA Launch + GPU 执行 + 同步等待。
   - 矩阵分配、编译与预热默认位于以上边界之外；若关注首次调用冷启动，则须将 CUDA 初始化、JIT 编译与自动调优显式纳入边界并单独报告。

<div class="callout" markdown="1">
<strong>工程准则：严禁跨边界对比数字</strong><br>
在同一实验报告中，若同时展示设备流时间与主机端到端时间，必须分别标注为<em>CUDA 事件 GPU 时间</em>与<em>单次调用端到端时间</em>。此外，CUDA 事件区间不仅包含核函数执行，还包含区间内所有的内存拷贝与流空闲气泡（stream idle gap），因此它并不必然等于 Profiler 报告的单核纯执行时长。
</div>

---

## 二、精准计时原语、多流 DAG、PDL 与 CUPTI vs CUDA Events 方差剖析

### 1. 三种基础计时范式对照

- **手动背靠背批处理 CUDA Events（热缓存模式）**：在预热 500 次并同步后，用一对 `torch.cuda.Event(enable_timing=True)` 包裹连续 `repeat=100` 次调用，取 `start.elapsed_time(end) / calls`，执行 `rounds=5` 轮并取中位数。这种模式反复读写同一组矩阵，属于**热缓存（warm-cache）稳态吞吐**评估。
- **TVM `tvm_tirx.testing.bench.bench(timer="event")`（冷 L2 独立采样模式）**：以毫秒预算（如 `warmup=25`, `repeat=100`）经由短校准换算为调用次数；在**每次被测调用的 `start` 事件之前**向 GPU 写入一块 256 MiB 缓冲区以冲刷 L2 缓存，轮间引入 `cooldown_s=1.0` 冷却，最终输出 `impls`（五轮均值，单位 μs）与 `round_samples`（各轮样本）。注意 TIRx-kernels 的 `run_bench` 在非分布式模式下默认 `timer="proton"`，测事件时间需显式传入 `timer="event"`。
- **同步挂钟单次调用（端到端延迟模式）**：每次采样前先 `torch.cuda.synchronize()` 排空历史队列，记录 `t0 = time.perf_counter()`，调用 `fn()` 后再次 `torch.cuda.synchronize()` 才停止计时。由于 CUDA 启动默认异步，缺少第二次同步测到的只是主机入队耗时。

### 2. 多流 DAG 与单流 PDL 计时拓扑

当单个算子横跨多个 CUDA 流并发执行时，不能只在默认流上插桩，必须通过 GPU 侧的 `wait_event` 构造完整的分叉-汇合（Fork-Join）有向无环图，保证所有分支严格落在 `[start, end]` 之内，同时不阻塞 CPU 提交：

```text
timing stream: start ────────────── wait(left_done, right_done) ── add ── end
                 │                                                   ▲
left stream:     └─► wait(start) ── sin ── left_done ────────────────┤
                 │                                                   │
right stream:    └─► wait(start) ── cos ── right_done ───────────────┘
```

在支持**程序化依赖启动（Programmatic Dependent Launch，PDL）**的自定义 CUDA / DSL 路径中，主核函数（primary）与次核函数（secondary）位于**同一条流**上，主核发出 `trigger` 后次核即可提前执行不依赖主核输出的前导准备（preamble），随后在 `wait` 处等待依赖就绪：

```text
primary:   initial work ── trigger ── remaining work
secondary:                     preamble ── wait ── dependent work
```

此时只需在主核之前记录 `start`、在次核之后记录 `end`，CUDA 事件即精确捕获整个重叠序列的端到端流耗时。需特别注意两个推论：
1. **时长超加性**：由于两核发生时间重叠，Profiler 报告的 $T_{\text{primary}} + T_{\text{secondary}}$ 可能**大于**完整操作的真实延迟，需通过 Nsight Systems 时间线核实重叠度。
2. **串行化回退正确性**：PDL 仅提供并发机会，运行时随时可能将两核串行执行；自定义实现必须在“重叠执行”与“严格串行”两种路径下均通过正确性测试。

### 3. 深度剖析：CUPTI vs CUDA Events 计时方差从何而来？

在同一个 B200 $4096 \times 4096$ BF16 GEMM + ReLU 工作负载上，本章实测出现了四个彼此不同的时间数值，这并非测试出错，而是底层计时机制与实验边界差异的必然体现：

| 测量来源 | 底层机制 | 实测耗时（B200） | 包含的额外项 / 扰动源 |
|---|---|---:|---|
| 无剖析 CUDA Events（单次算子样本） | 流队列内插 GPU 时间戳命令 | GEMM+ReLU 中位数 **105.152 μs**（区间 103.136 ~ 131.200 μs） | 含 GEMM + ReLU + 核间流间隙 + 主机提交抖动（尾延迟 131.2 μs） |
| Proton（100 次均值，热缓存） | CUPTI Activity GPU 硬件时间戳 | GEMM **87.00 μs** + ReLU **11.71 μs** = **98.71 μs** | 剔除流内提交气泡与主机延迟，纯核执行窗口，热 L2 稳态 |
| Nsight Systems（`--profile-once`） | CUPTI Activity + CUDA API 追踪 | GEMM **92.608 μs** + 间隙 **0.224 μs** + ReLU **10.944 μs** = **103.776 μs** | 单次采样（非百次均值），追踪回调与系统状态引起轻微波动 |
| Nsight Compute（`--set basic`） | 硬件性能计数器 + 内核重放 | GEMM **95.30 μs** | `--cache-control all` 强制刷缓存 + 重放 + 锁频/串行化扰动 |

从硬件实现角度看，**CUDA Events 与 CUPTI 的核心方差来源有四类**：

1. **时间戳注入位置与流气泡（Stream Bubble）**：CUDA Event 是一条排入硬件命令流（Pushbuffer / Command Stream）的信号记录指令，硬件分辨率通常在 ~0.5 μs 量级。若主机提交较慢，流在 `start.record()` 之后出现空闲等待，该空窗会被完整计入 `elapsed_time`；而 CUPTI Activity API（Proton / Nsight Systems 底层）直接读取 GPU 命令处理器在核函数实际派发（Kernel Start）与全部 CTA 退场（Kernel End）时锁存的纳秒级硬件时钟，完全剥离了流内空闲气泡。
2. **批处理平摊 vs 单次样本抖动**：连续提交 100 次调用再除以 100（背靠背批处理）能将 CUDA Event 自身的量化步长和首尾同步抖动缩小 $100\times$，且让 GPU 命令队列持续满载、消除主机喂料气泡；而单次样本（如 `--event-samples 20`）会忠实暴露偶发的主机 OS 抢占或驱动抖动（表现为 `max=131.200 us` 远高于 `median=105.152 us`）。
3. **缓存冷热耦合**：手动 Proton 会话与手动 CUDA Event 循环复用相同张量（热 L2）；而 `bench(timer="event")`、`bench(timer="proton")` 与 `ncu --cache-control all` 均主动破坏 L2 复用，使 DRAM 访存比例上升、单次耗时增加。
4. **剖析器插桩与状态重置开销**：CUPTI 缓冲区刷新、活动记录回传以及 NCU 多遍重放会改变设备热状态和内存控制器调度节奏，因此永远不能将 NCU 或 Nsight 报告中的 `Duration` 当作最终优化收益证据。

---

## 三、基准实验可控性深度解析：时钟锁定与 L2 缓存冲刷

想要让微秒级（甚至亚微秒级）的核函数优化对比具有统计显著性，必须主动控制两大非确定性变量：**GPU 时钟频率漂移**与**L2 缓存状态污染**。

### 1. 时钟锁定（Clock Locking）与热功耗漂移控制

现代 GPU（如 H100/B200）默认运行在动态 Boost 策略下：核函数刚启动时芯片温度低、功耗裕量充足，核心频率会冲上最高 Boost 档位；持续密集执行几秒钟后，芯片触达 TDP 功耗墙或温度上限，驱动会自动下调 SM 时钟频率，导致后续 `rounds` 呈现系统性变慢（单调漂移）。

工程上需区分**基准测试期的系统级锁频**与**NCU 剖析期的工具级锁频**：

| 控制层面 | 典型操作 / 参数 | 硬件行为与适用场景 |
|---|---|---|
| 系统级持久模式与锁频（基准测试期） | `nvidia-smi -pm 1`<br>`nvidia-smi -lgc <freq>,<freq>`<br>实验后 `nvidia-smi -rgc` 复位 | 将 SM 图形时钟固定在可持续频率（通常选略低于峰值 Boost、在满载 TDP 下不触发降频的频率），消除跨轮频率漂移 |
| 频率与降频原因监控 | `nvidia-smi -q -d CLOCK,POWER,TEMPERATURE` | 核查 `Clocks Event Reasons` 是否出现 `SW Power Cap` 或 `HW Thermal Slowdown`；记录基线时钟与功耗上限 |
| 预热与轮间冷却 | `warmup_calls=500`、`cooldown_s=1.0`、交替顺序（A-B-A-B） | 跳过首次驱动初始化与频率爬坡；避免某一实现始终在更冷或更热的芯片状态下被测 |
| NCU 剖析期时钟控制 | `--clock-control boost`<br>`--pipeline-boost-state stable` | NCU 在多遍重放（Replay）期间需要跨遍保持严格一致的频率与流水线加速态，否则不同重放遍采集的计数器之间会产生比例失真 |

<div class="callout" markdown="1">
<strong>何时选 <code>--clock-control base</code> 还是 <code>boost</code>？</strong><br>
<code>base</code> 锁在较低的基础频率，完全不会触及功耗墙，最适合做跨次 NCU 报告的确定性微架构比对；但降低 SM 频率会改变算力与 HBM 带宽的相对比值（使内核显得更偏向计算受限）。本章在 B200 上使用 <code>--clock-control boost --pipeline-boost-state stable</code>，目的是在贴近真实高频运行工况的同时，抑制 Blackwell 流水线动态 Boost 切换造成的跨遍抖动。
</div>

### 2. L2 缓存冲刷（L2 Flushing）的硬件定量原理

反复运行同一个 GEMM 内核时，输入矩阵 $A$、$B$ 与输出矩阵 $C$ 是否命中 L2 缓存，会极大改写有效带宽与延迟表现：

- **容量定量核算**：以本章 $4096 \times 4096$ BF16 GEMM 为例，三个矩阵的总字节数为：
  $$V_{\text{total}} = 3 \times 4096 \times 4096 \times 2\text{ B} = 96\text{ MiB}$$
  NVIDIA B200 的片上共享 L2 缓存容量约为 **126 MB**（作为对照，H100 为 50 MB）。由于 $96\text{ MiB} < 126\text{ MiB}$，在手动热缓存循环中，矩阵数据极易持续驻留在 L2 中，大幅降低实际 HBM 流量。
- **为何写入 256 MiB 缓冲区？**：`tvm_tirx.testing.bench.bench` 在每次 `start` 事件之前，向一块 **256 MiB** 的独立设备缓冲区执行写入。256 MiB 超过 B200 L2 容量的 $2\times$，足以依据硬件替换策略（如伪 LRU）把前一次调用遗留的 L2 缓存行几乎全部驱逐出片上缓存，使被测调用处于贴近单次独立推理/大网络层间切换的**冷 L2 状态**，且该冲刷写入严格位于计时区间之外。
- **核心误区澄清：`torch.cuda.empty_cache()` 绝对不冲刷 L2！**
  `torch.cuda.empty_cache()` 仅通知 PyTorch 的 `CUDACachingAllocator` 将空闲显存块归还给 CUDA 驱动，它操作的是主机侧内存管理元数据结构，**不会向 GPU 发起任何访存事务，也不会驱逐 GPU L2 缓存中的任何数据行**。

### 3. 实验条件一致性与延迟-吞吐量换算

在任何对比实验中，除缓存策略与时钟状态外，必须对齐三大维度：**数值语义**（dtype、layout、转置约定、对齐、累加精度、scale、mask、epilogue、容限）、**测量范围**（分配、转换、重置、辅助核、通信、同步）以及**调优条件**（workspace 上限、是否允许 per-shape autotuning 及搜索预算），并完整记录 GPU、驱动、CUDA、框架、编译器、算法库版本及所选算法配置。

将微秒级延迟 `t_us` 换算为稠密 GEMM 吞吐量的公式为：

$$\text{TFLOP/s} = \frac{2 \times M \times N \times K}{t_{\mu\text{s}} \times 10^6}$$

**分子与分母必须严格对齐同一工作边界**：
- 本章 B200 $4096^3$ BF16 GEMM + ReLU 的无剖析中位数为 $105.152\ \mu\text{s}$：
  $$\text{有效吞吐量（Effective TFLOP/s）} = \frac{2 \times 4096^3}{105.152 \times 10^6} \approx \frac{1.37439 \times 10^{11}}{1.05152 \times 10^8} \approx 1307\text{ TFLOP/s}$$
  此数值的分母包含了 ReLU，因此只能称为**有效吞吐量**；若要报告 GEMM 核函数本身的算力，分母必须是仅包裹 GEMM 的计时区间（例如 Proton 测得的 87.00 μs 对应约 1580 TFLOP/s）。报告注意力或融合算子时，还需明确分子口径是完整稠密规模、有效掩码元素，还是实际执行的计算量。

---

## 四、多级热点与时间线诊断：Proton + Nsight Systems

针对 `appendix/nsys_example.py` 中的 $4096 \times 4096$ BF16 GEMM + ReLU 工作负载，标准化排查分为三步：**无剖析基线 → Proton 核排序 → Nsight Systems 时间线与间隙拆解**。

### 1. Proton 快速定位热点核函数

运行 `--proton-calls 100`（前置 500 次预热）并借助 `proton-viewer` 合并查询 `count,time/ms` 与 `avg_time/us,time/ms`：

```text
target_operation               calls    avg/us    total/ms
├── GEMM kernel                  100      87.00        8.700   ◄── 累计耗时占比 88.1%，首要目标
└── ReLU kernel                  100      11.71        1.171
```

读表规则：先用完整核函数名核对调用次数（均为 100 次，排除多余辅助核），再**优先按累计时间 `time/ms`**（而非单次均值）排序锁定首要优化目标。

### 2. Nsight Systems 时间线捕获与 6 份核心统计表

在 `--profile-once` 模式下，脚本先完成 500 次预热并同步，再以 `cudaProfilerStart()` / `cudaProfilerStop()` 精确框定单次目标操作，并用 `torch.cuda.nvtx.range` 标注主机区间，配合 `--capture-range=cudaProfilerApi --capture-range-end=stop --sample=none --cpuctxsw=none` 获取低扰动第一遍时间线：

![实测 Nsight Systems 时间线：上方显示 CPU 侧 NVTX 区间与 CUDA API，下方显示同一条 GPU 流上的 GEMM 与 ReLU 执行区间](/assets/images/nsys_b200_timeline.svg)

命令行提取报告（务必加 `--force-export=true` 防止复用陈旧 SQLite）：
- **`cuda_gpu_sum`**（GPU 活动汇总）：BF16 GEMM 占 92.608 μs（89.4%），ReLU 占 10.944 μs（10.6%）。注意其 `Time` 百分比的分母仅是所列 GPU 活动 `Total Time` 之和，**既非挂钟时间占比，也非 GPU 利用率**。
- **`cuda_kern_exec_trace`**（主机 API 与核执行关联）：GEMM 的主机 Launch API 耗时 50.717 μs、无正向排队时间（内核在 API 返回前即已启动）；ReLU 的 API 耗时 13.474 μs、正向排队时间 `Queue Dur = 5.074 μs`。
- **`cuda_api_trace` / `cuda_api_sum` / `nvtx_*`**：核查 `cudaDeviceSynchronize` 的开始时间戳位于 ReLU 结束之后，说明该同步调用并未真正阻塞等待 GPU，测得时长主要为主机侧 API 开销。

区分三个极易混淆的“最贵”口径：
- 累计总耗时最大 → `cuda_gpu_sum` 的 `Total Time`（仅比核函数用 `cuda_gpu_kern_sum`）；
- 单组内最慢一次耗时 → `cuda_gpu_sum` 的 `Max`（无实例定位信息）；
- 具体哪一次调用最慢 → `cuda_kern_exec_trace` 的 `Kernel Dur`（结合 `Kernel Start`、PID/TID 与 GUI `Show in Events View` 定位）。

### 3. GPU 长间隙（Gap）的四段式数学分解与决策树

单条流上的空白不代表整卡空闲（例如 Stream 7 出现空窗时 Stream 8 可能正在执行 Kernel C）。必须先展开所有流、拷贝引擎及跨上下文活动（必要时加 `--gpuctxsw=true`）确认存在**采集范围内的设备级间隙**，随后将紧随间隙之后的核函数 $B$ 的时间戳与前一核函数 $A$ 对齐分解：

```text
GPU 间隙总跨度:  G = B_start - A_end

A_end ────────────── B_API_Start ──────── B_API_end ────────── B_start
  │◄── (1) 提交前主机延迟 ──►│◄── (2) API重叠 ──►│◄── (3) 有效排队 ──►│
```

三个分段（非互斥，可串联共存）的精确公式为：
1. **提交前主机延迟（Pre-launch Host Delay）**：$\Delta_{\text{host}} = \max(0,\ t_{B,\text{API start}} - t_{A,\text{end}})$
   - 若显著为正：说明主机线程迟迟未进入 Launch API，排查 Python/框架开销、隐式 CPU 同步、线程被 OS 换出或跨线程提交。
2. **启动 API 与间隙重叠段**：$\Delta_{\text{api}} = \left|\,[t_{A,\text{end}},\, t_{B,\text{start}}] \cap [t_{B,\text{API start}},\, t_{B,\text{API end}}]\,\right|$
   - 若占主导：结合 `API Dur`、线程状态与调用栈，区分驱动内部开销、CPU 调度延迟、运行时阻塞或 Profiler 自身开销。
3. **间隙内有效排队段**：$\Delta_{\text{queue}} = \max(0,\ t_{B,\text{start}} - \max(t_{A,\text{end}},\, t_{B,\text{API end}}))$
   - 若显著为正：排查同流先序任务、`cudaStreamWaitEvent` 跨流依赖、未采集上下文争抢或硬件调度资源竞争。

**典型例证**：
- 当 $t_{A,\text{end}} = 20\ \mu\text{s}$、$t_{B,\text{API}} = [95, 98]\ \mu\text{s}$、$t_{B,\text{start}} = 100\ \mu\text{s}$ 时，总间隙 $80\ \mu\text{s}$ 中有 **75 μs** 落在进入 Launch API 之前、3 μs 重叠 API、仅 2 μs 属于排队——根因在主机侧！
- 相反，在本章实测中 ReLU 的 `Queue Dur = 5.074 μs`，但 GEMM 与 ReLU 的实际 GPU 间隙仅为 `103.776 - (92.608 + 10.944) = 0.224 μs`，因为绝大多数排队时间与 GEMM 的执行期完全重叠。这直接证明 **`Queue Dur` 既不等于 GPU 间隙，也不能单独证明存在依赖阻塞**。

**第二遍长间隙深挖命令策略**：一旦在稳定复现长间隙的工作负载中确认需要查主机根因，切换到 Linux 第二遍诊断模板：`--trace=cuda,nvtx,osrt --sample=process-tree --osrt-threshold=1000`（过滤短于 1 μs 的常规系统调用，并隐式启用 `--cpuctxsw=process-tree`）；Python 3.9+ 可加 `--python-sampling=true` 获取 Python 栈；若仅查线程调度，改用 `--sample=none --cpuctxsw=process-tree` 降开销；怀疑事件依赖则单独开启 `--cuda-event-trace=true`（要求用户态驱动 $\ge 12.8$，注意其可能引入流间虚假依赖，若行为变化须立即关闭）。

---

## 五、Nsight Compute (`ncu`) 微架构诊断与 SOL / Stall 核查清单

选定最贵核函数（本例为 `regex:.*nvjet_sm100.*`）后，遵循**从宏观覆盖到微观停顿**的严格 5 步阅读顺序，并用 B200 BF16 GEMM 实测数据贯穿验证每一步计算。

### 1. B200 BF16 GEMM 定量解剖（`LaunchStats` → `Occupancy`）

在 NVIDIA B200 上，单 SM 硬件规格为：**65,536 个 32 位寄存器**、**228 KB 共享内存**、**最多 2,048 个驻留线程（64 Warps）**、**4 个 Warp 调度器（每调度器上限 16 Warps）**，整卡共 **148 个 SM**。

实测 `nvjet_sm100` 核函数（`Grid=512 blocks, Block=256 threads=8 warps, Cluster=4 blocks`）的资源核算如下：
- **寄存器上限**：每线程 255 寄存器 $\Rightarrow$ 单块占用 $255 \times 256 = 65{,}280 \le 65{,}536$；两块需 $130{,}560 > 65{,}536 \Rightarrow \text{Block Limit Registers} = 1$。
- **共享内存上限**：动态共享内存 $213.28\text{ KB} \le 228\text{ KB}$；两块至少需 $426.56\text{ KB} > 228\text{ KB} \Rightarrow \text{Block Limit Shared Mem} = 1$。
- **驻留与占用率**：两项资源各自独立把每 SM 块数锁死在 1（即最多 8 个驻留 Warp）：
  $$\text{Theoretical Occupancy} = \frac{1 \times 8\text{ warps}}{64\text{ warps}} = 12.50\%, \qquad \text{Achieved Occupancy} = 8.97\%$$
- **整卡波次**：全卡理论同时驻留 $148 \times 1 = 148$ 块，网格 512 块（128 个簇），因此：
  $$\text{Waves Per SM} = \frac{512}{148} = 3.46$$
  （对于启用 Thread-Block Cluster 的核函数，应以 NCU 报告值为准，编程估算可用 `cudaOccupancyMaxActiveClusters`）。网格覆盖充足，但单 SM 驻留 Warp 极少，为后续延迟隐藏能力埋下隐患。

### 2. Nsight Compute SOL（Speed Of Light）四象限诊断清单

`SpeedOfLight` 中的 Compute（最忙计算路径）、Memory（最忙访存侧路径）与 DRAM（外部 HBM 接口）各自采用**独立的可持续硬件峰值作为分母**，彼此**不可相加**，也不代表执行时间比例。按以下清单决定下一步采集与排查路径：

| SOL 象限工况 | 典型读数特征 | 第一时间要采集/查看的 NCU 章节 | 核心诊断逻辑与排查重点 |
|---|---|---|---|
| **① Compute 主导**（本例工况） | Compute 显著高于 Memory（如 77.74% vs 38.71%，DRAM 12.88%） | `ComputeWorkloadAnalysis` → `SchedulerStats` → `WarpStateStats` | **切忌直接断言 `compute-bound`！** 先对照 `Pipe Utilization` 活跃周期与 `Issue Slots Busy`：若流水线活跃但发射槽极空，必须下钻调度器与停顿状态查延迟隐藏不足 |
| **② Memory 主导** | Memory 显著高于 Compute | `MemoryWorkloadAnalysis` + `_Chart` + `_Tables` | 按 **DRAM 占比**二分：<br>• **DRAM 同样高**：聚焦 HBM 带宽、访存合并、数据复用与分块尺寸；<br>• **DRAM 偏低**：聚焦片上路径——L2 命中率、L1/TEX 吞吐、共享内存 Bank Conflict 或寄存器溢出引发的 Local Memory 流量 |
| **③ Compute 与 Memory 双低** | 两者均远低于硬件峰值 | `LaunchStats` → `Occupancy` → `SchedulerStats` → `WarpStateStats` | 先看 `Grid Size` / `Waves Per SM` 是否连 SM 都未填满（波次尾效应或块数太少）；若网格充足，则一定是**延迟受限（Latency-bound）**或**同步受限**，直接查 `No Eligible` 与主停顿项 |
| **④ Compute 与 Memory 双高** | 两者均逼近高位区间 | 同时展开计算与访存两路细节 | 在计算侧和访存侧各锁定 1 个最具体候选瓶颈，**严格执行单变量消融实验**（一次只改一项），以无剖析延迟裁决谁在关键路径上 |

### 3. 计算流水线双分母陷阱与调度器 Little's Law 推导

针对本例展开 `ComputeWorkloadAnalysis` → `SchedulerStats` → `WarpStateStats`（同一轮独立采集）：

1. **为什么 `TMEM / TC / Tensor (FP)` 活跃周期高达 ~78%，而 `Issue Slots Busy` 仅有 3.20%？**
   - `Compute Throughput Breakdown` 中，`Mem Tensor`（Blackwell 片上张量内存路径，区别于 HBM 和异步搬运引擎 TMA）为 77.74%，`Pipe Tc` 为 77.48%，`Pipe Tensor` 为 77.42%（三者统计的硬件活动存在覆盖，严禁相加），而 `Pipe Alu`（1.36%）、`Pipe Tma`（1.10%）、`Pipe Fma`（0.61%）极低。
   - 在 `Pipe Utilization` 中，同一流水线存在两个分母截然不同的视图：

| 流水线 | 活跃周期视图（`% of elapsed cycles`） | 指令速率视图（`% of peak instructions executed`） | 硬件物理解释 |
|---|---:|---:|---|
| `TMEM (Tensor Memory)` | 78.39% | 0.04% | 单条粗粒度 Tensor/TMEM 指令发射后会在硬件流水线中持续占据数十个周期，因此低发射频率即可维持高活跃周期 |
| `TC` | 78.12% | 0.38% | 同上；两视图分母不同，绝不可加减 |
| `Tensor (FP)` | 78.07% | 0.61% | 表明 Tensor Core 确实在做主力工作，但仍需检查调度器为何在剩余周期无法发射指令 |

2. **从 `SchedulerStats` 到 `WarpStateStats` 的定量恒等式（Little's Law 验证）**：
   单个 SM 有 4 个调度器，本核函数理论最多驻留 8 个 Warp $\Rightarrow$ `Theoretical Warps Per Scheduler` $= 8 / 4 = 2.00$（硬件上限 16）。实测每个调度器：
   - `Active Warps Per Scheduler` $= 1.44$（已驻留未完成）；
   - `Eligible Warps Per Scheduler` $= 0.04$（注意：**0.04 是平均 Warp 个数，不是 4%！**）；
   - `Issued Warp Per Scheduler` $= 0.04$；
   - `No Eligible` $= 96.11\%$（分母仅计入该子分区至少有 1 个在途 Warp 的周期），意味着有活跃 Warp 时，**96.11% 的周期里没有任何 Warp 就绪**，直接对应 `Issue Slots Busy = 3.20%`！
   - 进一步，根据每周期平均活跃 Warp 数与平均发射指令数的比值（排队论 Little's Law），每发射一条 Warp 指令所分摊的总 warp-cycles 为：
     $$\text{Warp Cycles Per Issued Instruction} = \frac{\text{Active Warps Per Scheduler}}{\text{Issued Warps Per Scheduler}} \approx \frac{1.44}{1 - 0.9611} = \frac{1.44}{0.0389} \approx 37.0\text{ warp-cycles/inst}$$
   - 这与 NCU `WarpStateStats` 报告的 **37.00 warp-cycles / issued instruction** 严丝合缝！其中 `Stall Long Scoreboard` 独占 **32.11 warp-cycles / issued instruction**，占全部归一化 warp-cycles 的 $32.11 / 37.00 \approx 86.8\%$。

<div class="callout" markdown="1">
<strong>核心概念纠偏：Warp-Cycle 占比 ≠ 核函数执行时间占比</strong><br>
1 个 Warp 在某状态停留 1 周期贡献 1 个 warp-cycle，4 个 Warp 同时停留该状态则贡献 4 个 warp-cycles。NCU 将累计 warp-cycles 除以已发射指令总数进行归一化，因此 <code>Stall Long Scoreboard</code> 占 86.8% 表示<strong>归一化的 Warp 等待周期占比</strong>，而非“如果消除该停顿就能提速 86.8%”。同样，NCU 规则给出的 <code>Est. Speedup</code> 只是模型估算，仅用于排优先级，真实加速必须由无剖析基准验证。
</div>

### 4. Nsight Compute Warp Stall 完整诊断核查清单

下表整合本章涉及及工程中最核心的 Warp 停顿状态，作为日常排查的速查清单：

| Stall 状态 | 硬件记分板 / 触发机理 | 优先关联检查的指标与页面 | 典型代码根因与优化杠杆 |
|---|---|---|---|
| **`Long Scoreboard`**（本例 32.11，占 86.8%） | 下一条指令依赖经由 **L1TEX** 路径返回的变长延迟访存（Global / Local / Surface / Texture；数据可能最终来自 L1、L2 或 DRAM） | `MemoryWorkloadAnalysis`（区分 L1/L2/DRAM 层级）+ `SourceCounters`（定位具体 SASS 加载指令） | • 提升驻留 Warp 数隐藏延迟（需同步破除所有 `Block Limit`）<br>• 提前发起异步加载 / 预取（TMA / `cp.async` 多级流水）<br>• 缩短加载到消费间的依赖链，检查是否寄存器溢出到 Local Memory |
| **`Short Scoreboard`** | 下一条指令依赖片上固定/短延迟单元结果（主要是 Shared Memory 读取、特殊函数或部分片上指令） | `MemoryWorkloadAnalysis_Tables`（Shared Memory Bank Conflict / Wavefronts）+ `SourceCounters` | • 消除共享内存 Bank Conflict（XOR Swizzle / Padding）<br>• 向量化加载（`ld.shared.v4`）与指令重排（将消费指令延后） |
| **`Barrier`** | 当前 Warp 已到达 CTA/Cluster 同步屏障（`__syncthreads` / `mbarrier`），等待其他 Warp 抵达 | `WarpStateStats` + **IKET 核内时间线**（量化各 Warp 角色到达时间差） | • 均衡各 Warp 的计算/搬运工作量，消除长尾 Warp<br>• 在 Warp 特化设计中调整生产者/消费者流水深度，避免消费者空等屏障 |
| **`Not Selected`** | 当前 Warp **已就绪**（依赖全满足、执行单元空闲），但本周期调度器选择了同子分区内的其他就绪 Warp | `SchedulerStats`（`Eligible Warps > 1`）+ `Issue Slots Busy` | • **良性拥挤信号**（说明延迟隐藏充足）；若同时某计算管线已满则接近发射/算力上限，可通过减少冗余标量指令、循环展开或指令融合进一步压缩总指令数 |
| **`LG Throttle` / `Tex Throttle`**（工程扩展） | L1TEX / LSU 访存指令队列已满，发射被背压阻塞 | `MemoryWorkloadAnalysis`（请求队列与合并度） | • 合并离散标量访存为 128-bit 宽向量加载，降低单位字节对应的指令请求密度 |
| **`Math Pipe Throttle`**（工程扩展） | 目标算术/Tensor 流水线输入队列满，需等待前序计算指令腾出槽位 | `ComputeWorkloadAnalysis`（对应 Pipe 活跃率） | • 已逼近该计算管线吞吐上限；检查低效指令占比（如隐式 FP32/INT 转换或地址计算），或重构算法减少总运算量 |

### 5. `SourceCounters` 源码关联与“科学假设-验证”闭环

- **定位到指令与源码行**：对于库核函数（如 `nvjet_sm100`），通过 `--section SourceCounters` 与 `--page source --print-source sass` 查看 `Warp Stall Sampling (Not-issued Samples)` 与 `Instructions Executed`，找到 `Long Scoreboard` 采样最密集的加载指令；对于自编 TIRx 核函数，先配置 `TVM_CUDA_COMPILE_MODE=nvcc` 和 `TVM_KERNEL_DUMP="$PWD/reports/tvm-kernels"` 在新进程中重编译以嵌入行号信息，再通过 `--import-source yes --source-folders "$TVM_KERNEL_DUMP"` 在 GUI 或 `--print-source cuda,sass` 中实现 CUDA 源码与 SASS 的逐行联动（也可用 `executable.mod.imports[0].inspect_source("cuda")` 查看生成代码）。
- **验证假设的两条独立正交实验**：
  1. **提升驻留 Warp 实验（警惕双约束陷阱）**：在本例中寄存器和共享内存的 `Block Limit` **同为 1**。若只降低寄存器用量而不降低共享内存，每 SM 仍只能驻留 1 块，占用率原地踏步！必须同时将所有限制项的 `Block Limit` 提升至 $\ge 2$，且同时监控是否因压缩寄存器引发 Local Memory 溢出，或因削减共享内存导致数据复用下降。
  2. **缩短依赖链实验**：保持驻留度不变，将加载/预取前移或拆分依赖链。由于 `Long Scoreboard` 按已发射指令归一化，单看该值下降不足以证明变快，必须走完严格三步验收：
     - **Step 1 正确性**：相同输入、相同 FP32 参考与容限下通过校验；
     - **Step 2 预测指标**：重采相同 NCU 章节，确认目标指标按预期移动（驻留实验看 Active/Eligible/Issued Warps；依赖链实验看 `Long Scoreboard`）；
     - **Step 3 真实延迟**：彻底关闭 Proton / Nsight / NCU，用原始的无剖析 CUDA Event 基线比对修改前后的中位数与样本波动。

---

## 六、核内 Warp 角色剖析：IKET（In-Kernel Event Tracing）

在 Hopper（`sm_90a`）与 Blackwell（`sm_100a`）的 Warp 特化（Warp-Specialized）核函数中，不同 Warp 分别扮演 TMA 生产者、MMA 消费者或 Epilogue 写回角色。Nsight Systems 只能看到整个核函数的一个实心色块，NCU 只能看到整块聚合后的 `Barrier` 平均值，而 **IKET** 能在单 CTA 内部为每个 Warp 角色画出 Perfetto 时间线。

以 `appendix/iket_example.py`（1 CTA = 64 线程 = 2 Warps）为例，其核内执行时序如下：

```text
Warp 0 (Producer): [mark:kernel_start]─[producer_load: 256 elems GMEM→SMEM]─[wait_for_data(短)]─┤
                                                                                                 │ cta_sync()
Warp 1 (Consumer): [mark:kernel_start]─[─────────── wait_for_data (显著拉长) ───────────────────]─┴─[consumer_compute: 2x+1]
```

**IKET 工程落地四项铁律**：
1. **依赖版本严格锁定**：TVM 0.26 绑定 `cutlass-4.6.0` 配置档，须安装精确版本 `nvidia-cutlass-dsl[cu13]==4.6.0`、`nvidia-cuda-nvdisasm==13.3.73`、`nvidia-cuda-nvrtc==13.2.78` 并确认 `run-iket --help` 可用（H100 上需将目标架构 `sm_100a` 改为 `sm_90a`）。
2. **编译与首次加载置于 `iket.run` 回调内**：`iket.run` 会在独立采集子进程中重启脚本，只有把 `tvm_tirx.tirx.compile()` 和 `.jit()` 放进 `profile_workload()`，才能在 IKET 激活期间完成插桩编译与加载。
3. **控制流区间严格成对平衡**：瞬时事件用 `mark()`，阶段区间用成对的 `range_push()` / `range_pop()`（或 `range_start()` / `range_end()`），沿任意 Warp 可能走到的每条分支都必须严格配对；务必显式标记等待区间（如 `wait_for_data`）以便在 Perfetto 中直接识别同步失衡。
4. **仅作诊断，不作测速**：IKET 注入的记录代码会改变生成的 SASS 并引入显著开销，正式延迟报告仍须回到未插桩的 CUDA Event 基线。

---

## 七、深度推导与自测思考题

{% details 思考题 1：为什么在 B200 上测 4096×4096 BF16 GEMM 时，torch.cuda.empty_cache() 无法消除热缓存偏差，而 256 MiB 缓冲写入可以？ %}
**问题**：假设你用手动 CUDA Event 循环连续测量 $4096 \times 4096$ BF16 GEMM（输入 $A, B$ 与输出 $C$ 复用同一显存地址），并在每次迭代前调用了 `torch.cuda.empty_cache()`。请问这是否达到了冷缓存（Cold L2）基准测试的要求？请定量说明。

**推导与解答**：
1. **计算工作集与 L2 容量关系**：
   $$V_{\text{GEMM}} = (4096 \times 4096 \times 2\text{ B}) \times 3 = 96\text{ MiB}$$
   NVIDIA B200 片上共享 L2 缓存容量约 126 MB，大于 96 MiB。因此复用相同矩阵地址时，前一次迭代访问过的 $A, B, C$ 缓存行会高度留存在 L2 中，下一次迭代直接命中 L2 而无需从 HBM 重新读取。
2. **为何 `torch.cuda.empty_cache()` 无效**：
   PyTorch 的 `empty_cache()` 仅释放 `CUDACachingAllocator` 持有的**空闲未分配**显存块给 CUDA 驱动，既不会移动当前存活张量 $A, B, C$ 的虚拟/物理地址，也不会向 GPU 发射任何内存读写指令去驱逐硬件 L2 缓存行。因此 L2 依然是热的。
3. **为何 256 MiB 写入有效**：
   `tvm_tirx.testing.bench.bench` 在每次 `start` 事件之前向一块 256 MiB 的独立设备缓冲执行写操作。$256\text{ MiB} > 2 \times 126\text{ MB}$，足以确保整片 L2 缓存的所有 Set 都被新写入的脏数据替换，将前一次迭代残留的矩阵数据驱逐回 HBM，从而在计时区间开始时建立一致的冷 L2 基线。
{% enddetails %}

{% details 思考题 2：给定 Nsight Systems 时间戳，定量拆解 GPU 长间隙并辨析 Queue Dur 陷阱 %}
**问题**：某次 Nsight Systems 采集在确认全卡无其他并发流活动后，于 `cuda_kern_exec_trace` 中读到以下两条记录（单位：μs）：
- 核函数 A：`Kernel Start = 10.0`，`Kernel Dur = 40.0`
- 核函数 B：`API Start = 42.0`，`API Dur = 12.0`，`Kernel Start = 62.0`，`Kernel Dur = 30.0`

请计算：(1) A 与 B 之间的实际 GPU 间隙 $G$；(2) Nsight Systems 报告的 B 的 `Queue Dur`；(3) 将 GPU 间隙拆分为“提交前主机延迟 / API 重叠段 / 间隙内有效排队段”，并指出下一步应优先查主机侧还是 GPU 侧。

**推导与解答**：
1. **起止时间戳还原**：
   - $t_{A,\text{end}} = 10.0 + 40.0 = 50.0\ \mu\text{s}$
   - $t_{B,\text{API end}} = 42.0 + 12.0 = 54.0\ \mu\text{s}$
   - 实际 GPU 间隙：$G = t_{B,\text{start}} - t_{A,\text{end}} = 62.0 - 50.0 = 12.0\ \mu\text{s}$。
2. **报告的 `Queue Dur`**：
   - `Queue Dur` 定义为从 API 返回到核函数启动的正向间隔：
     $$\text{Queue Dur} = \max(0,\ t_{B,\text{start}} - t_{B,\text{API end}}) = 62.0 - 54.0 = 8.0\ \mu\text{s}$$
3. **三段式间隙分解**：
   - 提交前主机延迟：$\max(0,\ 42.0 - 50.0) = 0\ \mu\text{s}$（主机在 A 结束前 8 μs 就已经进入 B 的 Launch API，因此**并非**主机调度迟到）；
   - 启动 API 重叠段：$|[50.0, 62.0] \cap [42.0, 54.0]| = 54.0 - 50.0 = 4.0\ \mu\text{s}$；
   - 间隙内有效排队段：$\max(0,\ 62.0 - \max(50.0, 54.0)) = 62.0 - 54.0 = 8.0\ \mu\text{s}$。
4. **诊断结论**：
   总间隙 $12.0\ \mu\text{s}$ 中，8.0 μs（占三分之二）落在 Launch API 返回之后的纯排队段，4.0 μs 落在 API 内部。应**优先排查 GPU 侧与流同步依赖**（如前序隐式事件等待 `cudaStreamWaitEvent`、跨上下文争抢或流队列排程，可用 `--cuda-event-trace=true` 与 `--gpuctxsw=true` 复核），同时检查 B 的 Launch API 为何耗时 12 μs（是否存在驱动侧参数准备或阻塞）。
{% enddetails %}

{% details 思考题 3：B200 双约束占用率优化可行性反推与 Warp-Cycle 归一化验算 %}
**问题**：针对本章 B200 BF16 GEMM 核函数（`Block Size = 256`、`Registers Per Thread = 255`、`Dynamic Shared Memory Per Block = 213.28 KB`），假设你正在优化一个同等配置的自研 TIRx 核函数，目标是让每个 SM 能同时驻留 **2 个线程块**（理论占用率从 12.50% 提升到 25.00%）。
(1) 请分别计算单线程寄存器上限与单块动态共享内存上限必须压低到多少以下（忽略驱动微小保留量与分配粒度）？
(2) 若修改后 NCU 测得每调度器 `Active Warps = 3.20`、`No Eligible = 92.00%`，请推算其 `Warp Cycles Per Issued Instruction` 约为多少？单凭 `Stall Long Scoreboard` 从 32.11 降到 28.00 能否断言核函数变快了？

**推导与解答**：
1. **双资源上限反推**（B200 每 SM 拥有 65,536 个 32 位寄存器、228 KB 共享内存）：
   - **寄存器约束**：2 个 256 线程块共 512 线程，故单线程寄存器上限为：
     $$R_{\max} \le \left\lfloor \frac{65{,}536}{2 \times 256} \right\rfloor = 128\text{ registers/thread}$$
     （实际受限于 SM 寄存器分配粒度，通常需 $\le 128$ 且经 NCU `Block Limit Registers` 实测确认）。
   - **共享内存约束**：2 个块共享 228 KB，故单块共享内存须压缩至：
     $$S_{\max} \le \frac{228\text{ KB}}{2} = 114\text{ KB/block}$$
     （还需扣除驱动保留空间，实际安全目标往往低于 ~112 KB）。
   - **工程警示**：必须**同时**满足 $R \le 128$ 与 $S \le 114\text{ KB}$ 才能让每 SM 驻留 2 块；且将寄存器从 255 压到 128 极易触发严重寄存器溢出到 Local Memory（反而暴增 L1TEX 压力），因此未必带来净加速。
2. **Warp-Cycle 归一化估算与判定**：
   - 有活跃 Warp 时，每周期平均发射概率（每调度器已发射 Warp 数）约 $1 - 0.92 = 0.08$：
     $$\text{Warp Cycles Per Issued Instruction} \approx \frac{3.20}{0.08} = 40.0\text{ warp-cycles/inst}$$
   - **不能单凭 `Stall Long Scoreboard` 下降断言变快**：该指标的分母是**已发射 Warp 指令数**。如果代码改动引入了额外标量/地址指令（或因溢出增加了局部内存指令），分母变大本身就能拉低每指令分摊的停顿周期，而总执行时间反而变长！最终加速结论必须由关闭所有 Profiler 后的无剖析 CUDA Event 中位数延迟来裁决。
{% enddetails %}
