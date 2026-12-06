上一章完成了 Blackwell `tcgen05` 单 warpgroup 的 GEMM 基础路径，但数据搬运仍由 128 个线程逐元素执行，且每个 K 分块都必须“搬完再算、算完再搬”。本精学版按硬件演化逻辑拆解第 4 步至第 6 步：**第 4 步**将访存卸载到 TMA 引擎并建立异步状态机，**第 5 步**构造多阶段 SMEM 环形缓冲区与相位代数，**第 6 步**将网格切换为持久化 CTA 池并通过 L2 分块重排提升带宽利用率——为下一章的 Warp 特化（Warp Specialization）铺平全部数据结构与同步基础设施。

## 演进全景：从第 3 步到第 6 步的架构变化

在深入细节前，先从硬件资源、访存代理与调度粒度四个维度对比各步演进：

| 演进阶段 | GMEM → SMEM 搬运 | SMEM 缓冲结构 | 核心同步原语 | 启动网格（$4096^3$） | 消除的瓶颈 / 仍保留的限制 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **第 3 步**（基线） | 128 线程手动逐元素拷贝 | 单槽位（`Asmem`, `Bsmem`） | `fence.proxy.async` + `cta_sync` | 2D `[32, 32]` = 1024 CTA | 线程指令发射与地址计算开销高；搬运与计算严格串行 |
| **第 4 步**（TMA） | 单线程发射 TMA 异步加载；尾声 TMA 异步存储 | 单槽位 + `Dsmem` | `mbarrier`（`expect_tx`/`complete_tx`）+ `bulk_group` | 2D `[32, 32]` = 1024 CTA | 消除线程级地址计算与搬运指令；仍无缓冲余量，无法预取 |
| **第 5 步**（双缓冲） | 单线程发射 TMA（预取前 `PIPE_DEPTH` 阶段） | `PIPE_DEPTH=2` 环形缓冲区 | `tma_bar[PIPE_DEPTH]` + `mma_bar[1]` + 双相位翻转 | 2D `[32, 32]` = 1024 CTA | 消除 SMEM 写后读存储冲突，支持预取；单 warpgroup 仍需等 MMA 完成再发下一次 TMA |
| **第 6 步**（持久化） | 同第 5 步 | 同第 5 步 | 同第 5 步 + 跨分块相位奇偶守恒断言 | 1D `[148]` = 148 持久化 CTA | 分摊 TMEM/mbarrier 初始化开销，通过 `l2_group_size=8` 提升 L2 命中；完全重叠留待第 7 步 Warp 特化 |

---

## 第 4 步精解：TMA 异步加载与存储的硬件状态机

### 为什么用 `tid == 0` 而非直接调用 `elect_sync()`？

在单 warpgroup（4 个 warp，共 128 线程）内核中，TMA 事务只需要**整个 CTA 内恰好 1 个线程**发射：
- `elect_sync()` 是 **warp 级**指令：在每个 warp 的活跃掩码中选出 1 条 lane。若 4 个 warp 无保护地共同执行 `elect_sync()`，会产生 **4 个发射者**，向 TMA 引擎重复发射 4 份完全相同的加载请求，直接破坏 `mbarrier` 的 `expect_tx` 字节计数。
- 因此必须先限定到单个 warp（如 `warp_id == 0` 再 `elect_sync()`），或在单 warpgroup 内核中直接用 `tid = warp_id * 32 + lane_id; if tid == 0:` 精确选中唯一线程。

### TMA 加载的 mbarrier 双计数状态机

`cta_sync()` 只能同步 SM 上执行指令的 CUDA 线程，而无法感知运行在独立硬件单元上的 TMA 引擎是否已完成 DMA 写入。Blackwell 采用共享内存中的 64 位 **mbarrier 对象**追踪异步加载，其内部维护三个核心状态分量：

$$\text{mbarrier 状态} = \big(\text{pending\_arrivals},\ \text{tx\_count},\ \text{phase}\big)$$

只有当 **$\text{pending\_arrivals} == 0$ 且 $\text{tx\_count} == 0$** 同时成立时，当前轮次（phase）才宣告完成，硬件随即将 `phase` 翻转（$0 \leftrightarrow 1$），并自动重装下一轮的初始到达计数。

![TMA 异步加载：同步流程](/assets/images/tma_sync_flow.svg)

以内核实际尺寸（`BLK_M=128, BLK_N=128, BLK_K=64`，数据类型 `fp16`，单元素 2 字节）为例，单次 K 迭代的完整字节数计算如下：

$$\text{Bytes}_A = 128 \times 64 \times 2 = 16{,}384\text{ B} = 16\text{ KiB}$$

$$\text{Bytes}_B = 128 \times 64 \times 2 = 16{,}384\text{ B} = 16\text{ KiB}$$

$$\text{expect\_tx} = (\text{BLK\_M} \cdot \text{BLK\_K} + \text{BLK\_N} \cdot \text{BLK\_K}) \times 2 = 32{,}768\text{ B} = 32\text{ KiB}$$

下面追踪一轮完整 TMA 加载中 `tma_bar[0]` 的精确状态变迁（假设初始化 `mbarrier.init(..., 1)`，初始相位 `phase = 0`）：

```text
时间步 | 执行主体        | 指令 / 硬件动作                                 | (pending_arr, tx_count, phase)
-------+-----------------+-------------------------------------------------+-------------------------------
T0     | init            | mbarrier.init(tma_bar, count=1)                 | (1,     0, phase=0)
T1     | tid == 0        | cp.async.bulk.tensor.2d (Asmem, 16384B)         | (1,     0, phase=0) [TMA 在途]
T2     | tid == 0        | cp.async.bulk.tensor.2d (Bsmem, 16384B)         | (1,     0, phase=0) [TMA 在途]
T3     | tid == 0        | mbarrier.arrive.expect_tx(tma_bar, 32768)       | (0, 32768, phase=0) [线程已到，等字节]
T4     | TMA 引擎        | A 分块写入 SMEM 完毕 → complete_tx(-16384)      | (0, 16384, phase=0) [未完成]
T5     | TMA 引擎        | B 分块写入 SMEM 完毕 → complete_tx(-16384)      | (0,     0, phase=1) ★ 翻转并重装为 (1,0,1)
T6     | 全部 128 线程   | mbarrier_wait(tma_bar, expected_phase=0) 返回   | 消费者观察到 phase 已离开 0，安全读取 SMEM
```

<div class="callout" markdown="1">
**工程要点：为何 TMA Load 之后不需要额外的 `fence.proxy.async`，而 TMA Store 之前必须有？**

1. **TMA Load → MMA 路径**：TMA 写入 SMEM 与 MMA 读取 SMEM 之间由 `mbarrier` 的 `complete_tx`（release 语义）和 `mbarrier_wait`（acquire 语义）建立因果序，SMEM 数据可见性已通过 mbarrier 传递给后续的异步 `tcgen05.mma`，无需额外代理栅栏。
2. **Thread Store → TMA Store 路径**：尾声阶段中，128 个线程通过普通通用代理（generic proxy）把寄存器中的 `fp16` 结果写入 `Dsmem`。通用代理与 TMA 异步代理（async proxy）属于不同内存一致性域，因此**必须**依次执行：
   - `T.ptx.fence.proxy.async_.shared__cta()`：将当前线程对 `Dsmem` 的通用写入刷出至异步代理可见；
   - `T.cuda.warpgroup_sync(10)`（降级为 `bar.sync 10, 128`）：确保全部 128 个线程均已完成写入和栅栏，避免 `tid == 0` 提前发射 TMA Store 读到半成品数据。
</div>

### TMA Load 与 TMA Store 同步机制对比

很多初学者容易混淆 TMA Load 与 TMA Store 的完成机制。下表将两者在 PTX 指令、代理栅栏、等待语义及可复用边界上逐项对照：

| 维度 | TMA Load（GMEM → SMEM） | TMA Store（SMEM → GMEM） |
| :--- | :--- | :--- |
| **PTX 拷贝指令** | `cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes` | `cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group` |
| **完成追踪机制** | 共享内存 **mbarrier**（按字节计数 `expect_tx` / `complete_tx`） | 线程私有的 **Bulk Async Group**（`commit_group` + `wait_group`） |
| **等待原语** | `T.cuda.mbarrier_wait(tma_bar, phase)` | `T.ptx.cp.async_.bulk.wait_group.read(0)` |
| **等待完成的语义** | SMEM 目标缓冲区已接收全部字节，消费者可读取 | TMA 引擎已读完 `Dsmem` 源缓冲区，**允许复用 `Dsmem`**（不保证远端 GMEM 全局可见） |
| **尾声辅助同步** | 无需额外 `bar.sync` | 前后各需一次 `warpgroup_sync(10)`（命名屏障槽位 10 / 16，参与线程数 128） |
| **SWIZZLE 分片原因** | `Asmem`/`Bsmem` 宽 `BLK_K=64` fp16 = **128 B**，恰好 1 个 `SWIZZLE_128B_ATOM` | `Dsmem` 宽 `BLK_N=128` fp16 = **256 B**，故拆为 `store_half in T.unroll(2)` 两次 `box=(128, 64)` 传输 |

注意上面最后一行隐藏在代码中的硬件几何约束：`SWIZZLE_128B_ATOM` 的行内原子宽度为 128 字节（即 64 个 `fp16` 元素）。`Dsmem` 逻辑宽度为 `BLK_N=128`（256 字节），因此尾声阶段循环 `store_half in T.unroll(2)`，每次通过 `box=(BLK_M, 64)` 搬运半个输出分块（128 行 × 64 列），完美对齐 128 字节 swizzle 原子。

### 内核配置五要素速查

在 `hgemm_v4` 中，与第 3 步相比新增的 5 处核心配置构成了标准 TIRx TMA 模板：
1. **`Tx.apply` 显式指派 PTX 指令**：传入 `box`、`coords`、`swizzle=3`（对应 128B swizzle）和 `mbar` 指针；
2. **`arrive.expect_tx` 字节数**：精确匹配 `(BLK_M * BLK_K + BLK_N * BLK_K) * F16_SIZE`；
3. **`mbarrier.init` 初始化**：由单线程初始化到达计数为 `1`（仅 `tid == 0` 抵达 `expect_tx`），随后执行 `fence.mbarrier_init.release.cluster()` 与 `cta_sync()`；
4. **`@T.inline` 辅助函数**：`tma_load(...)` 与 `mma(...)` 在编译期直接内联展开，可直接捕获外层 `Asmem`、`Bsmem`、`tma_bar` 等符号，零运行时调用开销；
5. **`commit_group()` + `wait_group.read(0)`**：在第二个 `warpgroup_sync(10)` 之前由 `tid == 0` 排空源缓冲区读取，确保 CTA 复用 `Dsmem` 或释放资源前不存在在途读取。

---

## 第 5 步精解：多级 SMEM 环形流水线、SRAM 预算与相位代数

第 4 步之所以无法将 TMA 加载与 MMA 计算重叠，根本原因在于 **SMEM 存储冒险（WAR / WAW 冲突）**：缓冲区只有 1 个槽位，下一轮 TMA 若提前写入，会直接踩踏当前 MMA 正在读取的操作数。第 5 步将 `Asmem` 和 `Bsmem` 扩展为深度 `PIPE_DEPTH` 的环形缓冲区（Ring Buffer），并为每个阶段分配独立的 `tma_bar[s]`。

![PIPE_DEPTH=2 时的目标调度](/assets/images/pipe_depth2.png)

### 交互式探索：Blackwell 多级流水线与 SRAM 容量预算

下方交互组件直观展示了不同流水线深度（`PIPE_DEPTH`）下的 SMEM 容量占用、阶段状态流转与延迟隐藏能力。你可以调整流水线阶段数，观察 SMEM 预算如何逼近 Blackwell B200 单 SM 的 228 KiB 上限：

<div data-widget="blackwell-pipeline"></div>

### Blackwell B200 SMEM 容量精确预算推导

对照 `hgemm_v5` 中的 `SMEMPool` 分配顺序，我们可以精确算出任意 `PIPE_DEPTH` $= P$ 下的共享内存开销：

1. **元数据区（对齐至 1024 B 基址）**：`tmem_addr`（4 B）+ `tma_bar[P]`（$8P$ B）+ `mma_bar`（8 B），经 `pool.move_base_to(1024)` 向上对齐为：
   $$S_{\text{meta}} = 1{,}024\text{ B} = 1\text{ KiB}$$
2. **操作数环形缓冲区（`Asmem` 与 `Bsmem`）**：每个阶段包含 `128×64` fp16 的 A 分块（16 KiB）与 `128×64` fp16 的 B 分块（16 KiB），单阶段共 32 KiB：
   $$S_{AB}(P) = P \times (16 + 16)\text{ KiB} = 32P\text{ KiB}$$
3. **尾声输出缓冲区（`Dsmem`）**：`128×128` fp16，与流水线深度无关：
   $$S_D = 128 \times 128 \times 2\text{ B} = 32{,}768\text{ B} = 32\text{ KiB}$$

因此，当 `Dsmem` 独立分配（未与 `Asmem`/`Bsmem` 复用物理空间）时，总动态 SMEM 需求为：

$$\text{SMEM}_{\text{total}}(P) = 1 + 32P + 32 = (33 + 32P)\text{ KiB}$$

对比 NVIDIA B200 单 SM 最大可用 SMEM（**228 KiB** = 233,472 B）：

| 流水线深度 $P$ | `Asmem` + `Bsmem` | `Dsmem` + 元数据 | 总 SMEM 需求 | 占 B200 单 SM（228 KiB）比例 | 可行性与说明 |
| :---: | :---: | :---: | :---: | :---: | :--- |
| $P = 1$（第 4 步） | 32 KiB | 33 KiB | **65 KiB** | 28.5% | 无预取，完全串行 |
| $P = 2$（第 5 步） | 64 KiB | 33 KiB | **97 KiB** | 42.5% | 经典双缓冲，建立环形槽位与阶段复用 |
| $P = 3$ | 96 KiB | 33 KiB | **129 KiB** | 56.6% | 可隐藏更长 GMEM 延迟波动 |
| $P = 4$ | 128 KiB | 33 KiB | **161 KiB** | 70.6% | 生产级常用深度（配合 Warp 特化） |
| $P = 5$ | 160 KiB | 33 KiB | **193 KiB** | 84.6% | 充裕的异步缓冲队列 |
| $P = 6$ | 192 KiB | 33 KiB | **225 KiB** | 98.7% | 独立 `Dsmem` 下的最大可行深度（余 3 KiB） |
| $P = 7$ | 224 KiB | 33 KiB | **257 KiB** | 112.7% | **溢出**（除非将 `Dsmem` 与 `Asmem`/`Bsmem` 进行生命周期重叠复用） |

此外，在 `hgemm_v5` 的 `tma_load` 与 `mma` 内联函数中可以看到关键的视图声明手法：

```python
transfer_tile = T.decl_tensor(Asmem.ptr_to([stage, 0, 0]), ty_args=[T.Tensor(
    (BLK_M, BLK_K), a_type, scope="shared.dyn", align=1024,
    layout=mma_shared_layout(a_type, SwizzleMode.SWIZZLE_128B_ATOM, (BLK_M, BLK_K)))])
```

因为每个阶段大小恰好是 $16{,}384\text{ B} = 16 \times 1024\text{ B}$，`Asmem.ptr_to([stage, 0, 0])` 天然满足 `align=1024` 字节对齐，将其重解释为 2D `SWIZZLE_128B_ATOM` 张量即可直接喂给 2D TMA 与 `tcgen05.mma` 描述符。

### 关键认知：第 5 步与第 7 步的时间线差异

源码特别指出：**第 5 步虽然建立了双缓冲和预取，但单 warpgroup 循环仍然要等当前 MMA 完成才发射下一次 TMA**。下面用时间线对比第 4 步、第 5 步与第 7 步的真实并发度：

```text
【第 4 步：单槽位串行】
TMA(k=0) ──▶ wait ──▶ MMA(k=0) ──▶ wait ──▶ TMA(k=1) ──▶ wait ──▶ MMA(k=1) ──▶ ...
                     (TMA 引擎空闲)          (Tensor Core 空闲)

【第 5 步：双缓冲 + 预取（单 warpgroup 顺序发射）】
Prologue: TMA(k=0,s0) + TMA(k=1,s1) [连续发射，TMA(1) 可与 MMA(0) 部分重叠！]
Loop k=0: wait_tma(s0) ─▶ MMA(k=0,s0) ─▶ wait_mma ─▶ TMA(k=2,s0)
Loop k=1:                                             └─▶ wait_tma(s1) ─▶ MMA(k=1,s1) ─▶ wait_mma ─▶ TMA(k=3,s1)
          ▲ 首次预取的 TMA(k=1) 在 MMA(0) 期间在后台传输；但 TMA(k=2) 直到 MMA(0) 彻底结束后才发射

【第 7 步目标：Warp 特化（生产者 Warp 与消费者 Warp 解耦）】
Producer Warp: TMA(0,s0) ─▶ TMA(1,s1) ─▶ [等 empty(s0)] ─▶ TMA(2,s0) ─▶ [等 empty(s1)] ─▶ TMA(3,s1)
Consumer Warp:            wait(s0) ─▶ MMA(0,s0) ─▶ signal empty(s0) ─▶ wait(s1) ─▶ MMA(1,s1) ...
```

可以看到，第 5 步虽然让 `TMA(k=1)` 与 `MMA(k=0)` 实现了首轮重叠，并且把 `TMA(k+2)` 放到下一轮 `MMA(k+1)` 之前发射（从而在后续迭代中也能让 `TMA(k+2)` 在后台与 `MMA(k+1)` 重叠！），但因为在单 warpgroup 内必须同步等待 `mma_bar` 才能继续执行发射代码，指令流仍被串行锁在同一个控制流里；而且当需要增加更多阶段或将 MMA 与 Epilogue 彻底解耦时，就需要第 7 步的 Warp 特化与双向空/满屏障（`empty_bar` / `full_bar`）。

### 双相位变量的模运算代数推导

为什么 `phase_mma` 每次迭代都翻转，而 `phase_tma` 仅在 `stage == PIPE_DEPTH - 1` 时翻转？我们直接写出第 $k$ 次迭代（$k = 0, 1, \dots, K_{\text{tiles}} - 1$）的精确数学映射：

1. **阶段索引**：
   $$\text{stage}(k) = k \bmod P$$
2. **MMA 屏障相位**：全部 $K_{\text{tiles}}$ 次迭代共用同一个 `mma_bar[0]`，第 $k$ 次迭代是该屏障的第 $k$ 轮使用（从 0 计），因此：
   $$\text{phase\_mma}(k) = k \bmod 2$$
   递推关系为每轮执行 `phase_mma ^= 1`。
3. **TMA 屏障相位**：第 $s$ 号槽位的屏障 `tma_bar[s]` 只在 $k = s,\ s + P,\ s + 2P,\ \dots$ 时被访问。因此在第 $k$ 次迭代时，当前 `tma_bar[stage(k)]` 处于其自身的第 $\lfloor k / P \rfloor$ 轮使用：
   $$\text{phase\_tma}(k) = \left\lfloor \frac{k}{P} \right\rfloor \bmod 2$$
   注意 $\lfloor (k + 1) / P \rfloor$ 相对 $\lfloor k / P \rfloor$ 恰好在 $k \bmod P = P - 1$（即 `stage == PIPE_DEPTH - 1`）处加 1！因此用位异或条件更新：
   ```python
   if stage == PIPE_DEPTH - 1:
       phase_tma ^= 1
   ```
   无需任何整型除法指令，就在每绕完一整圈环形队列后将 `phase_tma` 精确翻转一次。

{% details 深度追踪：PIPE_DEPTH=2、K_TILES=5 的完整主循环状态表（解答正文追踪练习） %}
当 `PIPE_DEPTH = 2`、`K_TILES = 5` 时：

**预取阶段（进入主循环前）**：
- `s = 0`：`tma_load(stage=0, k=0)` → 向 `tma_bar[0]`（第 0 轮，phase 0）登记 32 KiB；
- `s = 1`：`tma_load(stage=1, k=1)` → 向 `tma_bar[1]`（第 0 轮，phase 0）登记 32 KiB。

**主循环逐轮追踪表**：

| 迭代 `k` | `stage = k % 2` | `wait(tma_bar[stage], phase_tma)` | `wait(mma_bar[0], phase_mma)` | 迭代内翻转 `phase_mma` 后 | `next_k = k + 2` | 是否发射新预取？ | `stage == 1` 时翻转 `phase_tma` 后 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0** | `0` | `tma_bar[0]`, **phase=0** | `mma_bar[0]`, **phase=0** | `0 → 1` | `2 < 5` | **是**：`tma_load(stage=0, k=2)`（进入 `tma_bar[0]` 第 1 轮） | 否（仍为 `0`） |
| **1** | `1` | `tma_bar[1]`, **phase=0** | `mma_bar[0]`, **phase=1** | `1 → 0` | `3 < 5` | **是**：`tma_load(stage=1, k=3)`（进入 `tma_bar[1]` 第 1 轮） | **是**：`0 → 1` |
| **2** | `0` | `tma_bar[0]`, **phase=1** | `mma_bar[0]`, **phase=0** | `0 → 1` | `4 < 5` | **是**：`tma_load(stage=0, k=4)`（进入 `tma_bar[0]` 第 2 轮） | 否（仍为 `1`） |
| **3** | `1` | `tma_bar[1]`, **phase=1** | `mma_bar[0]`, **phase=1** | `1 → 0` | `5 < 5`（假） | **否**（无越界分块） | **是**：`1 → 0` |
| **4** | `0` | `tma_bar[0]`, **phase=0** | `mma_bar[0]`, **phase=0** | `0 → 1` | `6 < 5`（假） | **否**（无越界分块） | 否（仍为 `0`） |

**两个核心结论**：
1. **`phase_tma` 在何处翻转**：在 `k = 1` 和 `k = 3` 的末尾（即每次 `stage == PIPE_DEPTH - 1 == 1` 结束、环形指针即将绕回 `stage = 0` 开启新一圈时）翻转。
2. **为何最后两次迭代（`k = 3` 和 `k = 4`）不再发射预取**：预取循环在进入主循环之前已经提前加载了 `PIPE_DEPTH = 2` 个分块（`k = 0, 1`）；主循环第 `k` 步加载的是超前 2 步的分块 `next_k = k + 2`。到 `k = 2` 时，最后一个合法分块 `k = 4` 已经发出加载请求，因此最后 `PIPE_DEPTH = 2` 次迭代只需排空流水线中已经在途的数据，不能再发射越界加载。
{% enddetails %}

---

## 第 6 步精解：持久化内核、L2 分块重排与跨分块相位守恒

### 持久化内核解决了哪两类系统开销？

对于 $4096 \times 4096$ 输出、`BLK_M = BLK_N = 128` 的 GEMM，共有 $32 \times 32 = 1024$ 个输出分块。
- **非持久化（第 5 步）**：启动 1024 个 CTA。在 148 个 SM 的 B200 上，这相当于约 7 波（waves）CTA 反复创建与销毁；每个 CTA 都要执行一遍 `tcgen05.alloc`、`mbarrier.init`、`fence.mbarrier_init.release.cluster()`、`cta_sync()` 以及尾声的 `tcgen05.dealloc`。此外，CTA 的执行顺序完全交给硬件区块调度器（GigaThread Engine），内核无法控制分块之间的 L2 缓存局部性。
- **持久化（第 6 步）**：启动固定数量的 1D 网格 `grid=[SM_COUNT]`（B200 上 `SM_COUNT = 148`），每个 CTA 仅初始化 1 次 TMEM 和 mbarrier，然后在 `while tile_scheduler.valid():` 外层循环中持续领取并计算多个输出分块。

<div class="callout" markdown="1">
**架构澄清：`SM_COUNT` 不等于 CTA-to-SM 硬绑定**

启动 `SM_COUNT = 148` 个持久化 CTA，只是把网格规模设成与 B200 的 SM 总数一致，以匹配最大单波并发数。实际同时驻留多少 CTA、每个 CTA 落在哪个 SM 上，依然由资源占用率（TMEM / SMEM / 寄存器）和硬件调度器决定；CUDA 编程模型并不保证 `blockIdx.x == sm_id`。
</div>

### `ClusterPersistentScheduler2D` 与 `l2_group_size=8` 的 L2 局部性推导

为什么把连续的 8 行 M 分块打成一个分组（`l2_group_size=8`），先沿这 8 行向下扫完一个 N 列，再前进到下一 N 列？我们直接画出 $32 \times 32$ 输出分块网格左上角（前 2 组 × 前 4 列）的逻辑 Tile ID 编号：

```text
                 N 分块列索引 n_idx
                 0      1      2      3     ...    31
              +------+------+------+------+-----+------+
M 分块  m=0   |  0   |  8   |  16  |  24  | ... | 248  |  ┐
行索引  m=1   |  1   |  9   |  17  |  25  | ... | 249  |  │
        m=2   |  2   |  10  |  18  |  26  | ... | 250  |  │  Group 0
        m=3   |  3   |  11  |  19  |  27  | ... | 251  |  ├─ (8 行 M 分块)
        m=4   |  4   |  12  |  20  |  28  | ... | 252  |  │  共 8 × 32 = 256 个分块
        m=5   |  5   |  13  |  21  |  29  | ... | 253  |  │
        m=6   |  6   |  14  |  22  |  30  | ... | 254  |  │
        m=7   |  7   |  15  |  23  |  31  | ... | 255  |  ┘
              +------+------+------+------+-----+------+
        m=8   | 256  | 264  | 272  | 280  | ... | 504  |  ┐  Group 1
        ...   | ...  | ...  | ...  | ...  | ... | ...  |  ┘  (m = 8..15)
```

假设某一时刻有 $148$ 个持久化 CTA 同时并发执行第一波 Tile ID $0 \sim 147$，对比**朴素行主序**与 **`l2_group_size=8` 分组重排**在单个 K 步内需要从 GMEM 拉取的操作数工作集（Working Set）：

- **朴素行主序（无重排）**：Tile ID $0 \sim 147$ 覆盖 $148 / 32 \approx 4.625$ 整行 M，即 **5 个 A 行条带**和 **全部 32 个 B 列条带**：
  - 每 K 步唯一 A 分块数 = $5$，唯一 B 分块数 = $32$，总唯一加载分块数 = $37$ 个（每 148 个输出分块平均每分块需外部加载 $37 / 148 = 0.25$ 份）。看似不错，但当矩阵更宽（如 $N = 16384$，128 列）时，148 个 CTA 只覆盖 1.15 行，所有 128 个 B 列毫无复用（复用率暴跌至 1.15×）！
- **`l2_group_size=8` 分组重排**：Tile ID $0 \sim 147$ 落在 Group 0 的 $m \in [0, 7]$、$n \in [0, 18]$（因为 $\lceil 148 / 8 \rceil = 19$ 列）：
  - 唯一 A 分块数 = **$8$**（每个 A 分块被约 **18.5 个 CTA 共享**）；
  - 唯一 B 分块数 = **$19$**（每个 B 分块被 **8 个 CTA 共享**）；
  - 总唯一加载分块数仅 **$8 + 19 = 27$** 个！相比朴素行主序（37 个），L2 外部流量立降 **27%**，且该矩形工作集比例（$8 \times 19$）对任意大的 $N$ 均保持稳定，不会因为 $N$ 变宽而丧失 B 矩阵的 L2 复用。

### 跨分块 mbarrier 相位守恒的严格证明

在 `hgemm_v6` 中，外层循环每次开始处理新输出分块时，直接把局部相位重置为零：

```python
while tile_scheduler.valid():
    phase_tma: T.int32 = 0
    phase_mma: T.int32 = 0
```

同时，外层包装函数加入了严格的编译期断言：

```python
assert K % BLK_K == 0, "K must be divisible by BLK_K"
K_TILES = K // BLK_K
assert K_TILES % (2 * PIPE_DEPTH) == 0, (
    "K_TILES must be divisible by 2 * PIPE_DEPTH"
)
```

为什么条件恰好是 **`K_TILES % (2 * PIPE_DEPTH) == 0`**，而不是 `K_TILES % 2 == 0` 或 `K_TILES % PIPE_DEPTH == 0`？下面给出充要条件推导：

设流水线深度为 $P = \text{PIPE\_DEPTH}$，单个输出分块的 K 迭代数为 $T = K_{\text{tiles}}$。在单个输出分块开始前，所有硬件 mbarrier（`mma_bar[0]` 与 `tma_bar[0..P-1]`）都处于相位 `0`。要使下一个输出分块能够安全地从 `phase_tma = 0` 与 `phase_mma = 0` 重新起步，**每一个被复用的硬件 mbarrier 在该输出分块内经历的翻转次数都必须是偶数**：

1. **对 `mma_bar[0]`**：每个 K 迭代触发 1 次，总翻转次数为 $T$。回到相位 `0` 的充要条件为：
   $$T \equiv 0 \pmod 2$$
2. **对任意阶段屏障 `tma_bar[s]`（$s \in \{0, 1, \dots, P - 1\}$）**：它在迭代 $k = s,\ s + P,\ s + 2P,\ \dots < T$ 时触发，总翻转次数为：
   $$C_s = \left\lceil \frac{T - s}{P} \right\rceil$$
   由于 $C_0 \ge C_1 \ge \dots \ge C_{P-1} \ge C_0 - 1$，要使**全部 $P$ 个值 $C_0, C_1, \dots, C_{P-1}$ 同时为偶数**，不可能出现某些为 $2q$ 而另一些为 $2q - 1$（奇数）的情况——必须满足所有阶段触发次数完全相等且均为偶数，即存在整数 $q$ 使得 $C_0 = C_1 = \dots = C_{P-1} = 2q$：
   $$T = P \cdot (2q) = 2P \cdot q \iff T \equiv 0 \pmod{2P}$$

显然，$2P \mid T$ 自动蕴含 $2 \mid T$。以本章默认参数 $K = 4096,\ \text{BLK\_K} = 64,\ P = 2$ 为例：
- $T = 4096 / 64 = 64$；
- `mma_bar[0]` 翻转 $64$ 次（偶数 $\to$ 回到 phase 0）；
- `tma_bar[0]` 与 `tma_bar[1]` 各翻转 $64 / 2 = 32$ 次（偶数 $\to$ 均回到 phase 0）；
- $64 \bmod (2 \times 2) = 0$，断言成立！

<div class="callout" markdown="1">
**工程进阶：如何解除 `K_TILES % (2 * PIPE_DEPTH) == 0` 限制？**

如果实际业务中 $K_{\text{tiles}}$ 不是 $2P$ 的倍数（例如 $K_{\text{tiles}} = 5$、$P = 2$，参见上文追踪表：结束后 `tma_bar[0]` 停留在 phase 1，而 `tma_bar[1]` 停留在 phase 0，`mma_bar[0]` 停留在 phase 1），重置为 0 会立即导致死锁！生产级持久化内核只需两处小改动即可支持任意 $K_{\text{tiles}}$：
1. 将 `phase_mma`、`phase_tma` 以及全局环形槽位指针 `pipe_idx` 提升到 `while tile_scheduler.valid():` **循环之外**持久化维护（不再每分块清零）；
2. 跨分块延续环形队列的 `stage = pipe_idx % PIPE_DEPTH`，仅在 `stage == PIPE_DEPTH - 1` 时翻转 `phase_tma`。这样每个屏障的硬件相位与软件追踪相位永远精确同步，不受单分块 $K_{\text{tiles}}$ 奇偶性制约。
</div>

---

## 课后练习深度精解

{% details 练习 1 与 练习 2 完整解答：expect_tx 计数错误后果 & 为何每阶段需要独立 tma_bar %}
### 练习 1：`arrive.expect_tx` 字节计数偏小或偏大的后果

标准字节数为 $\text{expected} = (\text{BLK\_M} \cdot \text{BLK\_K} + \text{BLK\_N} \cdot \text{BLK\_K}) \times 2 = 32{,}768\text{ B}$。

1. **字节计数偏小（例如只登记了 $16{,}384\text{ B}$）**：
   - **过早放行（数据竞争 / 计算结果损坏）**：只要先抵达的一半数据（如 A 分块）通过 `complete_tx` 将 `tx_count` 扣减到 0，mbarrier 就会提前翻转相位，放行 `mbarrier_wait`。此时 MMA 会直接读取尚未写完的 B 分块，读到上一轮残留的陈旧数据或未初始化垃圾值。
   - **后续异步扣减破坏硬件状态机**：仍在途的剩余字节抵达后仍会向同一个 mbarrier 执行 `complete_tx`，可能使下一轮的 `tx_count` 下溢或引发未定义硬件行为（在 PTX 规范中，超过 `expect_tx` 的完成字节属于未定义行为）。

2. **字节计数偏大（例如登记了 $65{,}536\text{ B}$）**：
   - **永久死锁（Hang）**：A 和 B 两块分块全部写入 SMEM 后，硬件总共只会扣减 $32{,}768\text{ B}$，mbarrier 的 `tx_count` 永久停留在正值（$32{,}768 > 0$），永远不会触发相位翻转。所有等待在 `T.cuda.mbarrier_wait(tma_bar, phase)` 上的 128 个线程将无限自旋，导致内核挂死（timeout）。

---

### 练习 2：第 5 步中为何每个 SMEM 阶段都需要独立的 `tma_bar[s]`？

在双缓冲（`PIPE_DEPTH = 2`）预取阶段，发射线程在主循环开始前连续发起两个分块的异步加载：
- `tma_load(stage=0, k=0)`
- `tma_load(stage=1, k=1)`

如果两个阶段共用单个 `tma_bar`，会出现以下两个致命问题：
1. **无法区分单阶段完成状态（丧失流水线独立性）**：主循环第 `k=0` 轮只需要 `stage=0` 就绪即可启动 `mma(0)`，无需等待 `stage=1` 完成。如果共用单个屏障并汇总两次 `expect_tx`，`k=0` 被迫等待两个分块全部加载完才能开算；而如果按单分块大小分别触发，则无法分辨到底哪一个阶段先完成（TMA 传输不同全局内存区域时，各事务的完成顺序并不保证严格 FIFO）。
2. **多轮相位叠加冲突（重入破坏）**：当 `stage=0` 的加载已经完成并正在执行 `mma(0)` 时，`stage=1` 的预取仍在途。此时若两者共用一个 mbarrier，一次 `arrive.expect_tx` 尚未归零，另一次 `arrive.expect_tx` 就已经打入同一屏障，破坏了“一阶段一轮次”的确定性相位状态机。为每个阶段分配独立的 `tma_bar[s]`，就能把每个 SMEM 槽位的生命周期完全解耦，实现精准的按阶段等待与复用。
{% enddetails %}

{% details 练习 3 完整解答：$4096 \times 4096$ 输出在 B200（SM_COUNT=148）上的分块分配与负载均衡 %}
### 练习 3：输出分块总数与持久化 CTA 平均负载计算

给定输出矩阵尺寸 $M = 4096,\ N = 4096$，分块尺寸 $\text{BLK\_M} = 128,\ \text{BLK\_N} = 128$：

1. **输出分块总数**：
   $$N_M = \frac{4096}{128} = 32, \qquad N_N = \frac{4096}{128} = 32$$
   $$\text{Total Tiles} = N_M \times N_N = 32 \times 32 = 1{,}024\text{ 个输出分块}$$

2. **每个持久化 CTA 的平均与精确分块分配（`SM_COUNT = 148`）**：
   - 平均值：
     $$\frac{1{,}024}{148} \approx 6.9189\text{ 个分块 / CTA}$$
   - 精确整数分配（带余除法 $1024 = 148 \times 6 + 136$）：
     - 前 **136 个持久化 CTA**（`bx = 0..135`）各自处理 **7 个**输出分块；
     - 后 **12 个持久化 CTA**（`bx = 136..147`）各自处理 **6 个**输出分块。
   - **尾部波次效率（Tail Wave Efficiency）**：最后一波有 $136 / 148 \approx 91.9\%$ 的 SM 处于满载状态，相比某些导致极小尾波的网格尺寸已经相当均衡，且所有 148 个 CTA 都将 TMEM 与 mbarrier 的一次性初始化成本分摊到了 6～7 个输出分块上。
{% enddetails %}
