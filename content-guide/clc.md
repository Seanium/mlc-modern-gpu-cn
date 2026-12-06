<div class="callout" markdown="1">
**核心导览：从“单分块算得快”到“全芯片调度满”**

- **持久核函数（Persistent Kernel）** 让常驻 SM 的 CTA 或 CTA 集群（Cluster）在循环中连续处理多个输出分块（Output Tile），消除了每块重复启动 CTA、初始化 `mbarrier` 与分配 TMEM 的固定开销。
- **Blackwell 集群启动控制（Cluster Launch Control，CLC）** 在硬件发射队列层实现了**零状态迁移的工作窃取（Zero-State-Migration Work Stealing）**：核函数仍按完整输出空间发射网格，但已运行的常驻工作单元可异步取消队列中尚未启动的 CTA 或集群，直接接管其网格坐标。
- **异步流水隐藏调度延迟**：CLC 通过 `mbarrier`（记账 1 次 arrival + 16 字节 `tx-count`）与共享内存 16 字节响应包完成异步交付，让调度延迟完全重叠在当前分块的计算窗口内，与 TMA 隐藏访存延迟同构。
- **与计算主体完全解耦**：在 TIRx 中，GEMM Mainloop 与 Epilogue 只接收当前分块坐标，可在静态调度与 CLC 动态调度之间无痛切换。
</div>

第 5–8 章完整拆解了单个输出分块内部的硬件流水线：TMA 异步搬运、Blackwell `tcgen05` UMMA 矩阵乘、TMEM 片上累加器以及 `mbarrier` 阶段同步。然而，在真实的矩阵乘法与注意力算子中，输出矩阵往往被切分为成百上千个输出分块（例如 100 个甚至数千个 Tile）。此时，性能上限不仅取决于单个分块的算力利用率，更取决于一个全局调度问题：**硬件应如何将这些输出分块映射并动态分配给有限的 SM 资源？**

## 为什么静态调度会产生“启动尾波”？——尾波消除的量化数学

在讨论调度策略前，先统一术语：本章中的**工作单元（Worker）**指已经占据 SM 资源、处于活跃执行态、能够反复认领新分块任务的 CTA 或 CTA 集群（Thread Block Cluster）。

### 三种调度范式的演进动因

假设输出矩阵包含 $N_{\text{tile}}$ 个分块（例如 $N_{\text{tile}} = 100$），而当前 GPU 能够同时驻留的最大 CTA（或集群）并发槽位数为 $W$：

1. **朴素非持久网格发射（Direct / Non-Persistent Launch）**：发射 $N_{\text{tile}}$ 个 CTA，CTA $i$ 固定负责分块 $i$。由于通常 $N_{\text{tile}} > W$，GPU 只能分波次（Wave）发射，每当旧 CTA 退出释放 SM，再拉起新 CTA。每次拉起都要重复支付 CTA 初始化开销 $T_{\text{setup}}$（寄存器与 SMEM 清零、TMEM 分配、`mbarrier` 初始化等），且当 $N_{\text{tile}}$ 不能被 $W$ 整除时会产生严重的**波量化效应（Wave Quantization）**。
2. **静态持久调度（Static Persistent Scheduler）**：预先启动固定数量 $W_{\text{cfg}}$ 个常驻工作单元，每个工作单元按静态公式（如网格跨步 Grid-Stride）循环处理多个分块。以 12 个分块、4 个工作单元为例：

```text
worker 0: tile 0, 4, 8
worker 1: tile 1, 5, 9
worker 2: tile 2, 6, 10
worker 3: tile 3, 7, 11
```

静态调度几乎没有任务分发开销，但它隐含了两个在生产环境中经常失效的强假设：**（1）全部 $W_{\text{cfg}}$ 个工作单元能同时获得 SM 并齐头并进**；**（2）所有分块的计算耗时完全一致**。

### 尾波效应（Tail Wave）与负载均衡的数学建模

设单分块理想计算耗时为 $T_{\text{tile}}$（异构场景下第 $i$ 个分块耗时为 $t_i$），总工作量为 $\sum_{i=0}^{N_{\text{tile}}-1} t_i$。

#### 场景 A：波量化效率（均匀分块、无外部抢占）

对于非持久发射或无动态均衡的整波调度，所需波次数为 $K = \lceil N_{\text{tile}} / W \rceil$，波次利用率（Wave Efficiency）为：

$$
\eta_{\text{wave}} = \frac{N_{\text{tile}}}{W \cdot \lceil N_{\text{tile}} / W \rceil}
$$

当 $N_{\text{tile}} = kW + 1$（例如 128 个 SM 上运行 129 个 Tile）时，最后一波仅 1 个 SM 活跃、127 个 SM 闲置，全芯片利用率骤降至：

$$
\eta_{\text{wave}} = \frac{129}{128 \times 2} \approx 50.4\%
$$

#### 场景 B：静态持久调度遭遇部分 SM 占用（Partial SM Availability）

在多流并发（Multi-Stream）或多租户推理场景中，核函数启动时往往有 $W_{\text{busy}}$ 个 SM 正被其他核函数占用，因此立即可用的槽位数仅为 $W_{\text{avail}} = W - W_{\text{busy}} < W_{\text{cfg}}$。

对于上面 `12 tiles / 4 workers` 的例子，若初始仅有 $W_{\text{avail}} = 3$ 个 SM 可用：

- **静态持久调度**：硬件先发射 worker 0、1、2，它们各自连续执行完分配给自己的 3 个分块（共 9 个分块）后退出。在此期间，worker 3 一直滞留在发射队列中。直到某个 worker 退出释放 SM，worker 3 才得以启动，独自串行执行分块 `3, 7, 11`。于是总耗时暴涨至：

$$
T_{\text{static}} = \left(\left\lceil \frac{N_{\text{tile}}}{W_{\text{cfg}}} \right\rceil + \left\lceil \frac{N_{\text{tile}}}{W_{\text{cfg}}} \right\rceil\right) T_{\text{tile}} = 2 \cdot \left\lceil \frac{N_{\text{tile}}}{W_{\text{cfg}}} \right\rceil T_{\text{tile}}
$$

在 12 分块、4 工作单元、3 个可用 SM 的例子中，$T_{\text{static}} = (3 + 3)\,T_{\text{tile}} = 6\,T_{\text{tile}}$——后半段 $3\,T_{\text{tile}}$ 时间内，3 个 SM 中有 2 个完全闲置，形成严重的**串行启动尾波（Serialized Launch Tail）**。

- **Blackwell CLC 动态调度**：核函数直接发射包含 12 个 CTA 的完整网格（`blockIdx.x` $\in [0, 11]$）。初始仅 3 个 SM 可用，因此硬件先启动 CTA 0、1、2，将 CTA 3–11 保留在硬件发射队列中。一旦 CTA 0 算完分块 0，它立即从队列取消 CTA 3 并接管坐标 3，其余两个常驻 CTA 同理持续窃取队列中的挂起坐标。最终 3 个常驻 CTA 各算 4 个分块，总耗时压缩至理论下界：

$$
T_{\text{CLC}} = \left\lceil \frac{N_{\text{tile}}}{W_{\text{avail}}} \right\rceil T_{\text{tile}} = \left\lceil \frac{12}{3} \right\rceil T_{\text{tile}} = 4\,T_{\text{tile}}
$$

对比如下硬件执行时间轴（假设每块耗时 $1\text{ unit}$，初始仅 SM 0–2 可用）：

```text
时间轴 (unit):    0----1----2----3----4----5----6
[静态持久调度 (W_cfg=4, 初始仅 3 SM 可用)]
SM 0 (Worker 0): [ T0 ][ T4 ][ T8 ]| (退出)
SM 1 (Worker 1): [ T1 ][ T5 ][ T9 ]| (退出)
SM 2 (Worker 2): [ T2 ][ T6 ][T10 ]| (退出)
SM 0 (Worker 3): ...................[ T3 ][ T7 ][T11 ]  <-- 长尾！SM 1/2 空闲 3 拍
总耗时 = 6 units，平均并行度 = 12 / 6 = 2.0 SM (利用率 66.7%)

[Blackwell CLC (Grid=12, 初始仅 3 SM 可用)]
SM 0 (CTA 0):    [ T0 ][ T3 ][ T6 ][ T9 ]| (队列空, 退出)
SM 1 (CTA 1):    [ T1 ][ T4 ][ T7 ][T10 ]| (队列空, 退出)
SM 2 (CTA 2):    [ T2 ][ T5 ][ T8 ][T11 ]| (队列空, 退出)
总耗时 = 4 units，平均并行度 = 12 / 4 = 3.0 SM (利用率 100.0%，尾波完全消除！)
```

更关键的是，**如果在 $t = 1$ 时刻外部核函数结束并释放了第 4 个 SM**：静态持久核函数如果当初按低并发启动了较少 Worker，就永远无法用上新释放的 SM；而 CLC 核函数的网格中仍有大量挂起 CTA 在硬件发射队列里，GigaThread 网格调度器会自动将队列里的挂起 CTA（例如 CTA 6）直接发射到新空闲的 SM 3 上并发参与计算与窃取，实现**运行时动态弹性扩容（Elastic Scale-Up）**。

#### 场景 C：异构分块代价（边界、掩码、稀疏、融合 Epilogue）

当不同分块的耗时 $t_i$ 不相等时（例如 Causal Attention 中的下三角掩码导致不同 $Q$-Tile 的有效 $K/V$ 长度差异极大，或 GEMM 边界分块、稀疏块、融合算子分支开销不均）：

- **静态持久调度**的完成时间取决于最倒霉的那个工作单元所分到的总代价：

$$
T_{\text{static}}^{\text{het}} = \max_{w \in \{0, \dots, W_{\text{cfg}}-1\}} \sum_{i \in S_w} t_i
$$

如果多个重负载分块恰好按步长撞进同一个 Worker 的静态集合 $S_w$，其他 Worker 早已退出，全局延迟被该 Worker 严重拖垮。

- **CLC 动态工作窃取**在数学上等价于经典的**在线贪心列表调度（List Scheduling）**。只要任务队列非空，就不会出现任何工作单元空闲等待的情况。根据 Graham 定理，在 $W_{\text{avail}}$ 个活跃工作单元上的总完成时间满足严格上界：

$$
T_{\text{CLC}}^{\text{het}} \le \frac{1}{W_{\text{avail}}} \sum_{i=0}^{N_{\text{tile}}-1} t_i + \left(1 - \frac{1}{W_{\text{avail}}}\right) \max_{0 \le i < N_{\text{tile}}} t_i
$$

第一项是完美负载均衡的理想下界，第二项表明最坏情况下尾波长度绝不超过单个最慢分块的耗时（若再配合降序网格排序，将重分块放在网格前端优先执行，尾波将进一步逼近最小分块耗时）。

## Blackwell CLC 硬件工作窃取机制详解

### 零状态迁移与“精确一次（Exactly-Once）”不变量

CLC 之所以比传统软件抢占或迁移轻量化几个数量级，在于一个精妙的硬件洞察：**被取消的 CTA 从未真正启动过**。

- 在 GigaThread Engine 的硬件发射队列中，一个处于 `Pending` 状态的 CTA 或 Cluster 尚未分配任何物理寄存器文件（RF）、共享内存（SMEM）或 TMEM，也没有创建任何 Warp 上下文。
- 当运行中的 CTA 0 发起取消请求并选中 `Pending` 状态的 CTA 3 时，硬件仅需在发射队列中将 CTA 3 原子地标记为 `Canceled`，并将它原本应得的 3D 网格坐标 `blockIdx = (3, 0, 0)` 编码为 16 字节写回 CTA 0 的共享内存。**零寄存器拷贝、零上下文切换、零 SMEM/TMEM 重建**。

由此，网格中每一个坐标 $c \in \text{Grid}$ 的状态机严格遵守**精确一次（Exactly-Once）语义不变量**：

```text
                   ┌──► [Launched] ──► 作为独立常驻 CTA/Cluster 正常启动执行 tile(c)
                   │
[Pending in Queue] ┤ (硬件发射队列原子仲裁，二者严格互斥)
                   │
                   └──► [Canceled & Stolen] ──► 坐标 c 通过 16B SMEM 响应移交现有 Worker 执行 tile(c)
```

任何网格坐标都不会被遗漏，也绝不会被两个工作单元重复计算。

### CTA 粒度 vs Thread Block Cluster 粒度

需要明确区分两个常被混淆的概念：

- **Thread Block Cluster（线程块集群，Hopper 引入）**：一种并发执行与片上协作模型，将若干 CTA 绑定协同调度到同一 GPC 内，允许集群级同步（Cluster-Scope Barrier）以及通过分布式共享内存（DSMEM）跨 CTA 直接互访 SMEM（也是 Blackwell 2-CTA UMMA 的基础）。
- **Cluster Launch Control（CLC，Blackwell 引入）**：一种与集群执行模型解耦的**硬件动态调度机制**，既可用于 1-CTA（普通单块）网格，也可用于多 CTA 组成的 Cluster 网格。

当调度单位是包含多个 CTA 的 Cluster（设集群维度为 $(C_x, C_y, C_z)$）时：
- 单次成功的 CLC 取消请求会原子地接管**一整个挂起的 Cluster**；
- 硬件通过 `get_first_ctaid` 返回该被取消 Cluster 中**首个 CTA**（集群内局部坐标为 $(0,0,0)$ 的领头块）的全局网格坐标 $(x_0, y_0, z_0)$；
- 正在运行的 Cluster 中，每个成员 CTA 只需将基准坐标与自身在 Cluster 内的局部块索引 $(r_x, r_y, r_z)$ 相加，即可唯一恢复各自的全局网格坐标：

$$
(x_{\text{self}},\, y_{\text{self}},\, z_{\text{self}}) = (x_0 + r_x,\, y_0 + r_y,\, z_0 + r_z)
$$

## PTX 原语、16 字节响应协议与 Async/Generic Proxy 内存序

单次 CLC 工作窃取由三条核心 PTX 指令协作完成，其底层异步机制与第 5 章的 TMA、第 8 章的 `mbarrier` 一脉相承。

### 三条核心 PTX 指令与记账规则

| PTX 指令 | 执行代理 / 特性 | 语义与硬件约束 |
| :--- | :--- | :--- |
| `clusterlaunchcontrol.try_cancel.async` | 异步发起（Async Proxy 写 SMEM） | 向网格调度器请求取消一个尚未启动的 CTA 或 Cluster；硬件将 16 字节编码响应写入指定 SMEM 地址，并通知关联的 `mbarrier` 完成 16 字节事务传输。 |
| `clusterlaunchcontrol.query_cancel.is_canceled` | 同步查询（Generic Proxy 读 SMEM） | 解析 16 字节响应，返回布尔谓词：`true` 表示成功接管挂起坐标；`false` 表示未能取消任何任务。 |
| `clusterlaunchcontrol.query_cancel.get_first_ctaid` | 同步查询（Generic Proxy 读 SMEM） | 解码并返回被取消 CTA（或被取消 Cluster 首个 CTA）的 `(x, y, z)` 网格坐标。 |

<div class="callout" markdown="1">
**工程铁律：发射线程数、`mbarrier` 记账与两条不可触碰的 UB（未定义行为）红线**

1. **单线程选举 vs 多线程发射**：通常在 CTA（或 Cluster）内仅选举 **1 个线程**发射 `try_cancel.async`，该线程同时对关联的 `mbarrier` 贡献 **1 次 Arrival** 并在 `tx-count` 中登记 **16 字节**（与单次 TMA 加载的 `expect_tx` 记账完全同构）。若错误地让多个线程同时执行该指令，硬件会发起多次独立取消请求——除非每个请求都分配了互不重叠的 16 字节 SMEM 槽位，且 `mbarrier` 的 Arrival Count 与 `tx-count`（每次 $+16\text{ B}$）全部精确匹配，否则必将触发内存覆盖或屏障死锁。
2. **红线一（失败即停）**：`is_canceled` 返回 `false` 通常意味着硬件发射队列已空，但也可能是网格调度器正准备调度更高优先级的核函数（主动停止将挂起任务移交给当前核函数）。**一旦观测到 `false`，工作单元必须立即退出请求循环；PTX 规范明确规定，在观测到失败后继续发射 `try_cancel` 属于未定义行为（Undefined Behavior）。**
3. **红线二（无哨兵值，先判再取）**：CLC 不使用 `-1` 等哨兵值表示“无任务”。**仅当 `is_canceled == true` 时，`get_first_ctaid` 的输出才有效；在取消失败后调用 `get_first_ctaid` 同样是未定义行为。**
</div>

### Async Proxy ↔ Generic Proxy 内存序与 Fence 协议

理解真实 CLC 核函数为何不会发生竞态，必须从 Blackwell 的**双代理（Dual Proxy）内存模型**切入：

- **写路径（Async Proxy）**：硬件网格调度器通过 **Async Proxy** 将 16 字节响应异步写入 SMEM，并自动扣减 `mbarrier` 的 `tx-count`。
- **读路径（Generic Proxy）**：线程执行 `query_cancel.is_canceled` 与 `query_cancel.get_first_ctaid` 时，通过普通访存通路（**Generic Proxy**）读取这 16 字节 SMEM。

等待 `mbarrier` 阶段翻转完成，只能保证 **Async Proxy 的 16 字节写入对当前线程已落盘**（解决 RAW：写后读）。然而在循环复用同一块 16 字节 SMEM 响应缓冲区时，还会出现 **WAR（读后写）跨代理竞态**：如果线程刚读完第 $k$ 轮的响应，尚未确保通用代理的读取已经对异步代理全局可见，就立刻发射第 $k+1$ 轮 `try_cancel.async`，硬件异步代理的新写入就可能提前覆盖第 $k$ 轮仍在读取（或同 CTA/Cluster 内其他线程尚未读完）的数据！

因此，生产级 CLC 代码必须维护完整的**双向同步闭环**：

```text
循环复用 16B SMEM response buffer 的完整同步闭环：
  ① [所有消费线程读完上一轮 response]
  ② CTA/Cluster 级线程同步 (bar.sync / mbarrier empty 信号)  <-- 确保无人再读旧缓冲
  ③ fence.proxy.async.shared::cta                            <-- 确立 Generic 读 → Async 写 偏序
  ④ 单线程：mbarrier.arrive.expect_tx(16B) + try_cancel.async <-- Async Proxy 发起下一轮写
  ⑤ [重叠窗口：执行当前 Tile 计算，完全隐藏调度延迟]
  ⑥ mbarrier.try_wait.parity(phase) ; phase ^= 1             <-- 确认 Async 写 16B 已完成
  ⑦ Generic Proxy 查询 is_canceled() / get_first_ctaid()      <-- 安全读取新坐标
```

若采用多级缓冲（例如 2 个或更多 16 字节响应槽位组成的环形队列，配合专职 Scheduler Warp），则无需等待所有计算线程释放同一槽位，只需管理对应的 `full_mbarrier` 与 `empty_mbarrier` 即可实现与 TMA 多级流水线完全一致的无锁轮转。

## 异步预取流水线：将调度延迟隐藏在计算背后

为了避免网格调度器的往返延迟直接暴露在两个分块之间（造成 Tensor Core 空泡），CLC 核函数采用**提前一拍预取（Prefetch-Ahead）**策略。每个工作单元从自身初始 `blockIdx` 对应的分块开始，每轮迭代执行 5 个步骤：

1. **尽早发起预请求**：在开始当前分块计算前，立即发射 `try_cancel.async` 预订下一个可能执行的分块；
2. **重叠计算当前分块**：在 CLC 请求处于飞行状态（In Flight）期间，全力执行当前分块的 TMA 加载、UMMA 矩阵乘与 Epilogue；
3. **等待屏障完成**：当前分块计算完毕后，等待该次 CLC 请求关联的 `mbarrier` 阶段翻转；
4. **查询取消状态**：调用 `is_canceled` 判断是否成功窃取到挂起坐标；
5. **分支续跑或退出**：若返回 `true`，调用 `get_first_ctaid` 解码下一分块坐标并进入下轮迭代；若返回 `false`，立刻 `break` 退出循环。

标准核心逻辑伪代码（省略 `mbarrier` 初始化、Phase 翻转管理与 Proxy Fence）：

```text
tile = decode(blockIdx)

while true:
    async_try_cancel(result, barrier)
    compute(tile)
    wait(barrier)

    if not is_canceled(result):
        break

    tile = decode(get_first_ctaid(result))
```

### 调度延迟隐藏条件（与 TMA 的结构同构性）

设硬件网格调度器完成一次 `try_cancel.async` 并经 Async Proxy 写回 SMEM 的端到端延迟为 $T_{\text{sched}}^{\text{CLC}}$（通常在数十至数百时钟周期量级），当前分块的计算耗时为 $T_{\text{tile}}$（典型 GEMM Tile 耗时在数千至数万时钟周期）。

- **先算后请求（串行模式）**：每分块有效周期为 $T_{\text{tile}} + T_{\text{sched}}^{\text{CLC}}$，调度延迟完全暴露在关键路径上。
- **先请求后算（CLC 异步重叠模式）**：每分块有效周期为：

$$
T_{\text{iter}} = \max\!\left(T_{\text{tile}},\, T_{\text{sched}}^{\text{CLC}}\right)
$$

只要满足延迟隐藏不等式：

$$
T_{\text{sched}}^{\text{CLC}} \le T_{\text{tile}}
$$

则在当前分块结束、执行 `wait(barrier)` 的瞬间，下一个分块的坐标大概率早已静静躺在 SMEM 中，等待屏障即刻命中返回，**净调度延迟趋近于零**。

```text
TMA 异步流水线：  [TMA 预取 Tile(k+1) 数据到 SMEM]  <=== 并行重叠 ===>  [Tensor Core 计算 Tile(k)]
CLC 异步流水线：  [CLC 预取 Tile(k+1) 网格坐标]     <=== 并行重叠 ===>  [Tensor Core 计算 Tile(k)]
```

## 全方位工程对比与 TIRx 解耦设计

在实际构建高性能 GPU 核函数时，除了非持久网格、静态持久调度与 Blackwell CLC，工程师有时还会考虑“基于全局内存原子计数器（`atomicAdd`）的软件动态持久调度”。下面从 9 个硬件与系统维度对四种方案做全景对比：

| 评估维度 | 非持久网格发射（Direct Grid） | 静态持久调度（Static Persistent） | 软件原子队列持久（Global `atomicAdd`） | Blackwell CLC 硬件动态调度 |
| :--- | :--- | :--- | :--- | :--- |
| **发射网格规模** | 覆盖全部 $N_{\text{tile}}$ | 固定常驻池 $W_{\text{cfg}}$（约等于 SM 数） | 固定常驻池 $W_{\text{cfg}}$ | 覆盖全部 $N_{\text{tile}}$（支持 CTA 或 Cluster） |
| **下一分块来源** | 不复用，每 CTA 仅 1 块 | 寄存器内确定性公式（worker ID + 迭代号） | 全局内存单点原子自增 | 硬件发射队列取消并返回挂起坐标 |
| **CTA 初始化开销** | 每块重复支付 $T_{\text{setup}}$ | 仅支付一次 | 仅支付一次 | 常驻 Worker 仅支付一次 |
| **抗外部 SM 抢占能力** | 尚可，但存在波量化尾波 | **极差**：被延迟启动的 Worker 形成长尾 | 较强，但无法自动扩容到新空闲 SM | **极强**：活跃 Worker 立即接管挂起任务 |
| **空闲 SM 动态扩容** | 自动发射到空闲 SM | 无法扩容（Worker 数已锁死） | 无法扩容（Worker 数已锁死） | **原生支持**：队列中未窃取的 CTA 自动上线 |
| **异构 Tile 负载均衡** | 依赖波次，尾波易受慢块拖累 | **差**：执行前锁死分配，无法重平衡 | 良好（动态领取） | **极佳**：硬件在线工作窃取（Graham 上界） |
| **任务获取开销与争用** | 无（但有重启开销） | 几乎为零（几条整数指令） | 高并发下 L2/DRAM 原子争用 + 无法异步隐藏 | 极低：16B SMEM 异步交付，完全隐藏在计算中 |
| **高优先级 Kernel 抢占友好度** | 良好（硬件逐波控制） | **差**：常驻池长期霸占 SM 直到跑完 | **差**：常驻池主动抢占计数器不肯退出 | **极佳**：硬件可直接令 `is_canceled=false` 温和排空 |
| **编程与同步复杂度** | 最低 | 低 | 中（需管理原子计数器与初始化/清零） | 中高（`mbarrier` tx-count、Phase、Proxy Fence、UB 边界） |

### 何时选静态，何时选 CLC？

核心决策原则非常清晰——**看调度环境的可预测性**：

```text
Static scheduling: derive the next coordinate from the worker ID and iteration
CLC scheduling:    receive a pending CTA or cluster coordinate from hardware
```

- **优先静态持久调度**：独占 GPU（可用 SM 数严格恒定）、所有输出分块计算代价高度均匀（如标准稠密大方阵 GEMM 且无边界不均、无多流混部），静态算术公式几乎零开销，代码最简洁。
- **优先 Blackwell CLC**：多核函数/多流并发导致可用 SM 数不可预测；或输出分块存在明显计算不均（例如边界 Tile、FlashAttention 因果掩码下三角、稀疏/MoE 分块、融合条件分支 Epilogue），以及需要配合系统级高优先级任务抢占的场景。

### TIRx 中的解耦抽象：可插拔分块调度器

无论采用静态调度还是 CLC 动态调度，**单个输出分块内部的计算主体完全相同**。在 TIRx 编程模型（第 10–14 章展开）中，最佳实践是将调度逻辑封装为独立的 **Tile Scheduler（分块调度器）**抽象层：

- **GEMM Mainloop 与 Epilogue**：只接收当前分块坐标 `(tile_m, tile_n)` 作为输入，完全不知道也不关心该坐标来自静态公式还是 CLC 的 `get_first_ctaid`。
- **调度器替换零侵入**：将静态持久调度器替换为 CLC 动态分块调度器时，无需改动一行 TMA 描述符、UMMA 指令或 TMEM Epilogue 代码，仅替换外层循环的 `next_tile()` 获取逻辑即可。

## 深度推导与自测思考题

{% details 思考题 1：尾波定量计算——128 SM 上 140 个 Tile 遭遇 32 个 SM 被外部核函数占用的性能对比 %}
**题目**：某 Blackwell GPU 上当前 Kernel 的并发槽位上限为 $W = 128$ 个 CTA，输出矩阵共划分为 $N_{\text{tile}} = 140$ 个均匀分块，单分块计算耗时均为 $T_{\text{tile}} = 10\,\mu\text{s}$（忽略极小的单次启动与 CLC 异步调度开销）。启动瞬间，另一个并发流上的核函数占用了 $W_{\text{busy}} = 32$ 个 SM，且该外部核函数将在 $t = 25\,\mu\text{s}$ 时结束并释放全部 32 个 SM。请分别计算以下三种调度方案的总执行时间：
1. 静态持久调度（按满芯片配置 $W_{\text{cfg}} = 128$ 个 Worker，静态均分 140 个 Tile，前 12 个 Worker 各分 2 块，后 116 个 Worker 各分 1 块）；
2. 软件静态/固定池持久调度（若因保守仅启动 $W_{\text{cfg}} = 96$ 个 Worker，但内部采用无开销动态队列）；
3. Blackwell CLC 动态调度（发射 140 个 CTA 的完整网格）。

**解析**：
- 初始可用 SM 数为 $W_{\text{avail}} = 128 - 32 = 96$。
- **方案 1（静态持久，$W_{\text{cfg}} = 128$）**：
  - 初始 96 个 SM 启动了 Worker 0–95，其中 Worker 0–11 各有 2 块（耗时 $20\,\mu\text{s}$），Worker 12–95 各有 1 块（耗时 $10\,\mu\text{s}$）。
  - 在 $t = 10\,\mu\text{s}$ 时，Worker 12–95 全部完成并退出，腾出 84 个 SM。此时排队的 Worker 96–127（共 32 个，每人 1 块）立刻上线，并于 $t = 20\,\mu\text{s}$ 完成。
  - **换一种更糟糕的常见排列**：如果静态分配是把 2 块分给了最后 12 个 Worker（Worker 116–127），那么 Worker 0–95 在 $t = 10\,\mu\text{s}$ 退出后，Worker 116–127 才启动并连续算 2 块，总耗时高达 $10 + 20 = 30\,\mu\text{s}$！若初始被占用的 SM 更多（如 64 个 SM 被占，仅 64 个可用）且每 Worker 均分 2 块，则后 64 个 Worker 要等到 $t = 20\,\mu\text{s}$ 才启动，总耗时恶化至 $40\,\mu\text{s}$。
- **方案 2（固定 96 Worker 动态池）**：
  - 前 $10\,\mu\text{s}$ 完成 96 块，剩余 $140 - 96 = 44$ 块在第 2 拍由 44 个 Worker 完成，总耗时 $20\,\mu\text{s}$。
  - 若总分块数是 $N_{\text{tile}} = 280$，即使外部核函数在 $t = 25\,\mu\text{s}$ 释放了 32 个 SM，由于该核函数只启动了 96 个 Worker，剩余 32 个 SM 将一直闲置，总耗时固定为 $\lceil 280/96 \rceil \times 10 = 30\,\mu\text{s}$。
- **方案 3（Blackwell CLC，完整网格）**：
  - 对 $N_{\text{tile}} = 140$：前 $10\,\mu\text{s}$ 96 个 CTA 完成 96 块，随后各窃取 1 块完成余下 44 块，总耗时 $20\,\mu\text{s}$，且完全不受静态分配顺序影响。
  - 对 $N_{\text{tile}} = 280$：$t \in [0, 20)\,\mu\text{s}$ 期间 96 个活跃 CTA 完成 $96 \times 2 = 192$ 块，队列剩余 88 块；$t = 20\,\mu\text{s}$ 时 96 个 CTA 立刻窃取完最后 88 块（甚至若外部核函数提前在 $t = 15\,\mu\text{s}$ 释放 32 个 SM，硬件队列会自动把挂起 CTA 立刻派发到这 32 个新空闲 SM 上共同吞吐，进一步缩短大规模多波作业的完工时间）。
{% enddetails %}

{% details 思考题 2：在 2-CTA Cluster 中复用单个 16 字节 CLC 响应槽位时，为何必须同时使用线程同步与 Proxy Fence？ %}
**题目**：在 `2x1x1` Cluster 的 CLC 持久 GEMM 核函数中，假设仅在 SMEM 中分配了 **1 个** 16 字节的 `clc_response` 缓冲区循环复用。如果在 `mbarrier.try_wait.parity` 返回后，领头线程（Warp 0 Lane 0）读出 `is_canceled == true` 和 `first_ctaid` 后，立刻就为下一轮发射新的 `clusterlaunchcontrol.try_cancel.async`，会发生哪两种致命的竞态条件？该如何修复？

**解析**：
会发生以下两种典型的 **WAR（Write-After-Read，读后写）数据竞态**：

1. **同代理/跨线程 WAR 竞态**：即使领头线程自己已经读完了 `clc_response`，Cluster 内的其他 Warp（如负责 TMA 加载的 Producer Warp、负责 UMMA 的 MMA Warp、负责 Epilogue 的 Warp，以及 Cluster 内另一个 CTA 的线程）可能仍在从 SMEM 读取本轮的 `clc_response` 或由其广播出的坐标。若没有先通过 CTA/Cluster 级同步（如 `bar.sync` 或消费完成 `empty_mbarrier`）确认所有消费者均已读完，新一轮 `try_cancel.async` 写回的 16 字节将直接破坏其他线程正在读取的旧响应。
2. **跨代理（Generic Proxy → Async Proxy）内存序竞态**：即便所有线程在 Generic Proxy 下逻辑上已经执行完读取指令，在松散内存模型下，Generic Proxy 的读操作并不自动对 Async Proxy 的后续写操作保序。硬件必须在发出新的 `try_cancel.async` 之前，显式插入 `fence.proxy.async.shared::cta`（或对应的 cluster 作用域代理栅栏），向硬件内存子系统声明“所有先前的 Generic Proxy 访存必须在后续 Async Proxy 写入该 SMEM 地址之前完成”。

**修复方案**：
- **单槽位方案**：消费者读完后到达 `empty_mbarrier`（或执行 Cluster 同步）$\rightarrow$ 领头线程等待确认全部读完 $\rightarrow$ 执行 `fence.proxy.async` $\rightarrow$ 发射下一轮 `try_cancel.async`。
- **多槽位环形队列方案（SOTA 实践）**：在 SMEM 中分配 $S$ 个 16 字节响应槽位（如 $S = 2$ 或 $4$），配合长度为 $S$ 的 `full_mbarrier[S]` 与 `empty_mbarrier[S]`，与 Warp 专业化（Ch 14）的 TMA 流水线保持一致，从而彻底消除槽位复用等待。
{% enddetails %}

{% details 思考题 3：当队列里明明还有未计算的 Tile 时，为什么 `is_canceled` 也可能返回 `false`？此时强行退出循环会不会丢掉这些 Tile？ %}
**题目**：规范指出，`clusterlaunchcontrol.query_cancel.is_canceled` 返回 `false` 除了“队列已空”之外，还可能是因为网格调度器正准备调度一个更高优先级的核函数。如果正在运行的 Worker 此时严格按规范立刻退出循环，发射队列里剩下的那些挂起 Tile 不会丢失吗？这种机制为何对系统级调度至关重要？

**解析**：
1. **绝对不会丢失任何 Tile**：请回顾 CLC 的**精确一次（Exactly-Once）不变量**。`is_canceled` 返回 `false` 意味着硬件**拒绝取消**那些仍在发射队列中排队的挂起 CTA/Cluster——它们依然完好无损地留在硬件发射队列里处于 `Pending` 状态！
2. **剩余 Tile 的去向**：当前活跃的 Worker 收到 `false` 后优雅地退出并释放其占用的 SM 资源。高优先级核函数随即利用刚释放的 SM 快速执行并完成；待高优先级核函数释放 SM 后，网格调度器会自动将之前留在队列中那些 `Pending` 状态的原核函数 CTA/Cluster 正常发射出去，确保剩余的每一个 Tile 都被完整计算。
3. **系统级意义**：传统静态持久核函数（或软件 `atomicAdd` 持久核函数）一旦占满 SM 就会“霸占”芯片直至全部任务跑完，高优先级推理请求（如低延迟 Prefill/Decode 或通信核函数）只能干等或被迫触发昂贵的上下文抢占（Context Preemption）。Blackwell CLC 将调度权收归硬件网格调度器——硬件只需对现有 Worker 的 `try_cancel` 返回 `false`，就能以**零上下文保存代价**实现温和的协同排空（Cooperative Drain），兼顾了极致吞吐与多任务低延迟 QoS。
{% enddetails %}
