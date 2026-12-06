在 Blackwell（SM100）之前的 GPU 架构中，矩阵乘法的累加器（Accumulator）始终驻留在通用寄存器文件（Register File，RMEM）中。随着 Tensor Core 算力与单条 MMA 指令 Tile 尺寸的指数级增长，寄存器文件容量迅速成为制约流水线重叠与 Epilogue 设计的首要瓶颈。Blackwell 引入了每 SM 独立 **256 KB 的 Tensor Memory（TMEM）**，将累加器存储与通用寄存器文件彻底解耦。本章精学版将从架构动机出发，逐层展开 TMEM 的 `128 Lane × 512 Column` 二维寻址、动态分配生命周期、`tcgen05.ld/st` 数据通路体积公式与异步内存序协议。

<div class="callout" markdown="1">
**核心机制速览**

- **物理规格与解耦**：每 SM 配备独立 256 KB TMEM，组织为 `128 Lanes × 512 Columns × 32-bit/cell` 二维空间；累加器与缩放因子（scale factor）可直接驻留 TMEM，无需占用通用寄存器文件（RMEM）。
- **动态列分配协议**：通过 `tcgen05.alloc` 沿 Column 维度按 2 的幂（32/64/128/256/512 列）动态申请，每列自动附带全部 128 个 Lane；释放前必须执行 `tcgen05.relinquish_alloc_permit` 再调用 `tcgen05.dealloc`。
- **硬连线 Lane 窗口**：`tcgen05.ld` 与 `tcgen05.st` 为 Warp 级协同指令，Warpgroup 内 4 个 Warp 各自硬连线绑定 32 个连续 Lane，共同覆盖 128 行；数据搬运量与每线程寄存器数由 `.shape` 和 `.num` 精确决定。
- **显式异步等待与跨线程定序**：`tcgen05.ld` 需配合 `tcgen05.wait::ld`，`tcgen05.st` 需配合 `tcgen05.wait::st`；跨 Warp 消费数据还必须叠加线程同步与 `tcgen05.fence`。
</div>

## 为什么需要 TMEM：寄存器文件（RMEM）解耦的定量分析

在 Hopper（SM90）及更早架构中，单个 SM 的通用寄存器文件上限恒定为 **65,536 个 32-bit 寄存器（256 KB）**，且单线程上限为 255 个寄存器。当 MMA 累加器存放在 RMEM 中时，会触发严峻的容量与发射模型双重瓶颈。

以一个典型的 $128 \times 256$ FP32 累加器 Tile 为例进行定量核算：

$$\text{单份累加器容量} = 128 \times 256 \times 4\text{ B} = 131{,}072\text{ B} = 128\text{ KB}$$

如果在一个 Warpgroup（128 线程）内保存这份累加器，每个线程仅用于存放累加器本身就需要消耗：

$$\frac{128 \times 256}{128\text{ threads}} = 256\text{ 个 32-bit 寄存器/线程}$$

这不仅直接触及单线程 255 寄存器的硬件天花板，如果 Kernel 还希望做 **累加器双缓冲**（一边由 Tensor Core 计算下一块 Tile，一边由 Epilogue 将上一块 Tile 写回 GMEM），则需要 $256\text{ KB}$，瞬间耗尽整个 SM 的全部 RMEM，彻底剥夺 TMA 预取 Warp、地址计算与 Epilogue 标量运算的寄存器预算，导致严重的 Register Spilling（溢出到本地内存）或被迫缩小 MMA Tile 尺寸。

Blackwell 通过在 SM 内部增设与 RMEM、SMEM 物理隔离的 **256 KB 专用 TMEM**，实现了架构级的 **寄存器文件解耦（Register-File Decoupling）**：

| 架构维度 | Hopper (SM90, `wgmma`) | Blackwell (SM100, `tcgen05.mma`) |
| --- | --- | --- |
| 累加器驻留位置 | 通用寄存器文件（RMEM，256 KB/SM） | 专用张量内存（TMEM，256 KB/SM） |
| 单 SM 片上核心存储总量 | 256 KB RMEM + 228 KB SMEM | 256 KB RMEM + 228 KB SMEM + **256 KB TMEM** |
| MMA 指令发射方式 | Warpgroup 级（128 线程协同锁死累加器寄存器） | **单线程异步发射**（无需占用计算 Warp 的寄存器） |
| 累加器双缓冲可行性 | $128 \times 256$ FP32 双缓冲耗尽全部 RMEM，难以实现 | 256 KB TMEM 刚好容纳两份 $128 \times 256$ FP32（各 256 列），零 RMEM 压力 |
| RMEM 解放收益 | 计算与访存争抢寄存器端口与容量 | 通用寄存器完全释放给地址生成、Softmax/Epilogue 与 Warp 特化 |

<div class="callout" markdown="1">
**架构直觉：从“计算线程持有累加器”到“硬件专用池托管累加器”**

在前几章中，《数据布局及其表示法》引入了 `TLane` 和 `TCol` 坐标轴，《跨代 GPU 的 Tensor Core 操作数布局》追踪了累加器与块缩放因子的数据通路，《Blackwell Tensor Core》展示了 `tcgen05.mma` 将输出直接写入 TMEM。本质上，TMEM 把 Tensor Core 的**高频写回目标**从昂贵的多端口通用寄存器文件中剥离出来，仅在真正需要执行 Epilogue 激活函数或写回 SMEM/GMEM 时，才按需通过 `tcgen05.ld` 分批拉入少量寄存器。
</div>

## 二维物理结构与 32 位地址编码（128 Lanes × 512 Columns）

TMEM 并非传统的一维线性字节数组，而是一个原生**二维地址空间**。在 PTX 规范中，两个坐标维度分别称为 **Lane** 与 **Column**；在 TIRx 的布局表示法中，对应的硬件轴符号为 `TLane` 与 `TCol`。

![TMEM 是一个包含 128 个 Lane 位置与最多 512 个 Column 位置的二维地址空间](/assets/images/tmem_grid.png)

必须严格区分两个极易混淆的术语：
- **TMEM Lane（`TLane`）**：TMEM 二维存储阵列的行地址坐标，取值范围为 $0 \dots 127$。
- **Thread Lane ID（`lane_id`）**：CUDA 线程在 Warp 内的编号（`threadIdx.x % 32`），取值范围为 $0 \dots 31$。

每个 CTA 在 TMEM 中沿 Lane 维度固定拥有 **128 个位置**，沿 Column 维度最多拥有 **512 个位置**。每个 `(Lane, Column)` 存储单元（cell）的位宽恒定为 **32 bit（4 字节）**。由此可直接验证单个 SM 的 TMEM 物理总容量：

$$\text{Capacity}_{\text{TMEM}} = 128\text{ Lanes} \times 512\text{ Columns} \times 4\text{ B/cell} = 262{,}144\text{ B} = 256\text{ KB}$$

### 32 位 TMEM 地址 `taddr` 的硬件位域结构

在 Blackwell PTX 中，传给 `tcgen05.mma`、`tcgen05.ld`、`tcgen05.st` 与 `tcgen05.dealloc` 的 TMEM 地址操作数是一个 32 位无符号整数 `taddr`（类型为 `.b32` / `uint32`）。硬件将该 32 位地址切分为高 16 位（Lane 坐标）与低 16 位（Column 坐标）：

```text
 31                23 22        16 15            9 8                 0
+--------------------+------------+---------------+-------------------+
|   Reserved (0)     | Lane [6:0] | Reserved (0)  |  Column [8:0]     |
+--------------------+------------+---------------+-------------------+
|<------- 高 16 位：TLane 坐标 ------>|<------- 低 16 位：TCol 坐标 ------>|
         范围: 0 .. 127 (7 bit)             范围: 0 .. 511 (9 bit)
```

对应的寻址编码公式为：

$$\text{taddr}(\text{lane}, \text{col}) = (\text{lane} \ll 16) \mid \text{col}$$

由于每次动态分配都是在 **Column 维度**上切分一块连续区间（自动包含全部 128 个 Lane），`tcgen05.alloc` 返回的基地址 `tmem_addr[0]` 中，高 16 位（Lane 基址）为 `0`，低 16 位存储所分配区域的起始列号 `base_col`。此后，若要访问同一分配区域内偏移 $\Delta\text{lane}$ 行、$\Delta\text{col}$ 列的子块，地址算术极其简洁：

$$\text{taddr}_{\text{sub}} = \text{tmem\_addr}[0] + (\Delta\text{lane} \ll 16) + \Delta\text{col}$$

在 TIRx 中，开发者无需手动进行位运算，通过 `T.cuda.decl_tmem` 与 `TileLayout` 即可将逻辑张量坐标 `(m, n)` 绑定到 `(TLane, TCol)` 硬件坐标上，后续代码直接通过 `tmem[m, n]` 索引，由编译器自动完成底层的位域偏移计算。

## TMEM 动态分配生命周期与协议约束

TMEM 的空间并非在编译期静态声明，而是在 Kernel 运行时由硬件分配器动态管理。分配的最小粒度与合法列数 `n_cols` 严格限定为 2 的幂：

| 合法 `n_cols` | 覆盖 Lane 数 | 占用 TMEM 容量 | 占单 SM 总容量比例 | 典型用途示例 |
| ---: | ---: | ---: | ---: | --- |
| 32 | 128 | 16 KB | 6.25% | 轻量缩放因子缓冲区或小型累加器 |
| 64 | 128 | 32 KB | 12.5% | $128 \times 64$ FP32 累加器 |
| 128 | 128 | 64 KB | 25% | $128 \times 128$ FP32 累加器 |
| 256 | 128 | 128 KB | 50% | $128 \times 256$ FP32 单缓冲，或两份 $128 \times 128$ 双缓冲 |
| 512 | 128 | 256 KB | 100% | 两份 $128 \times 256$ FP32 双缓冲（占满整个 SM 的 TMEM） |

### 完整 TIRx 分配、绑定与释放范式

在后续的 TIRx Kernel 中，完整的 TMEM 资源管理遵循以下三个标准步骤。

**第一步：通过 `SMEMPool` 预留基址槽位，并由单个 Warp 执行 `tcgen05.alloc`**

```python
from tvm_tirx.backend.cuda.lang import SMEMPool

pool = SMEMPool()
tmem_addr = pool.alloc((1,), "uint32")
pool.commit()

if warp_id == 0:
    T.ptx.tcgen05.alloc.cta_group__1.sync.aligned.shared__cta.b32(
        tmem_addr.ptr_to([0]), 256
    )
```

这里有三个关键的硬件行为必须吃透：
1. **`tmem_addr` 驻留在 SMEM 中**：`tcgen05.alloc` 将分配成功后获得的 32 位 TMEM 基地址写入该 SMEM 槽位。如果当前 SM 上空闲列数不足（例如其他常驻 CTA 尚未释放 TMEM），`tcgen05.alloc` 会**阻塞等待（blocking）**，直到硬件回收足够的空闲列。
2. **Warp 级协同（切忌单线程调用）**：`if warp_id == 0` 选中的是整个 Warp 0 的 **全部 32 个线程**，它们必须携带完全一致的 `n_cols` 参数同时执行 `tcgen05.alloc`。**绝对不能**加上 `and lane_id == 0` 试图改成单线程调用，否则将违反 PTX `.sync.aligned` 的 Warp 协同语义导致未定义行为或死锁。
3. **跨 Warp 可见性广播**：`tcgen05.alloc` 仅由 Warp 0 执行并写入 SMEM 槽位 `tmem_addr`。在其他 Warp 读取 `tmem_addr[0]` 之前，Kernel 必须执行恰当的内存栅栏（fence）与 CTA 级同步（如 `__syncthreads()` / `bar.sync`），确保基地址对全 CTA 可见。

**第二步：通过 `T.cuda.decl_tmem` 声明张量视图与二维布局**

```python
tmem = T.cuda.decl_tmem(tmem_addr[0], ty_args=[T.Tensor(
    (128, 256), "float32", scope="tmem",
    layout=TileLayout(S[(128, 256) : (1@TLane, 1@TCol)]),
)])
```

该声明将逻辑形状 `(128, 256)`、元素类型 `float32` 的张量视图绑定到 `tmem_addr[0]`，布局 `S[(128, 256) : (1@TLane, 1@TCol)]` 显式规定逻辑行 `m` 以步长 1 映射到 `TLane`，逻辑列 `n` 以步长 1 映射到 `TCol`。此后代码只需写 `tmem[m, n]`，即可由布局自动翻译为硬件坐标。

**第三步：放弃分配权限并显式释放 TMEM**

```python
if warp_id == 0:
    T.ptx.tcgen05.relinquish_alloc_permit.cta_group__1.sync.aligned()
    T.ptx.tcgen05.dealloc.cta_group__1.sync.aligned.b32(tmem_addr[0], 256)
```

- `tcgen05.relinquish_alloc_permit` 通知硬件调度器：当前 CTA 承诺此后不再发起任何新的 `tcgen05.alloc` 请求（释放硬件上的分配许可权，有助于同一 SM 上等待 TMEM 的其他 CTA 避免死锁并尽快推进）。执行该指令后，该 CTA 禁止再调用 `tcgen05.alloc`。
- `tcgen05.dealloc` 归还此前申请的 256 列 TMEM。**Kernel 退出前必须显式释放每一笔已分配的 TMEM**，且在进入清理流程前，必须保证所有访问该区域的异步 MMA、`tcgen05.cp`、`tcgen05.ld`、`tcgen05.st` 均已彻底完成。

### 分配生命周期状态机与单调非递增约束

将上述操作串联起来，单个 CTA 的 TMEM 状态流转遵循严格的单向状态机：

```text
 [未分配]
    │  warp 0: tcgen05.alloc(tmem_addr, N_cols)   [阻塞直至空闲列足够]
    ▼
 [已分配，仅 Warp 0 可见]
    │  fence + CTA 同步 (bar.sync)                 [广播 tmem_addr 至全 CTA]
    ▼
 [全 CTA 活跃使用期]
    │  decl_tmem -> tcgen05.mma / tcgen05.cp / tcgen05.ld / tcgen05.st
    │  (若存在多次 alloc，必须满足 N_1 >= N_2 >= ... 单调非递增)
    ▼
 [异步操作排空]
    │  等待所有 MMA (mbarrier) 与 ld/st (wait::ld/st) 完成 + CTA 同步
    ▼
 [放弃权限并释放]
    │  warp 0: tcgen05.relinquish_alloc_permit()
    │  warp 0: tcgen05.dealloc(tmem_addr[0], N_cols)
    ▼
 [安全退出 Kernel]
```

如果同一个 CTA 按程序顺序发起多次分配，PTX 强制要求**单调非递增（monotonically non-increasing）列数规则**——后一次分配请求的列数绝不能大于先前的任何一次：

```text
256 columns -> 128 columns   valid
128 columns -> 256 columns   invalid
```

<div class="callout" markdown="1">
**为什么硬件强制要求“先大后小”的单调非递增分配？**

单个 SM 的 512 列 TMEM 是由多个常驻 CTA 共享的片上硬件资源池，硬件采用类似伙伴系统（buddy allocator）的对齐块机制按 2 的幂（32/64/128/256/512）切分列区间。如果允许一个 CTA 先占住小块（如 128 列）再动态追加大块（如 256 列），在多 CTA 并发驻留同一 SM 时极易造成两个 CTA 互相持有小块并无限阻塞等待大块的**硬件级死锁**，同时加剧连续对齐列空间的外部碎片化。因此，Kernel 在设计阶段就必须算清最大 TMEM 需求（通常一次性申请总列数，再在逻辑上按列偏移切片复用），而不能运行时扩容。
</div>

### `cta_group::1` 与 `cta_group::2` 协同分配对比

在 Blackwell 的 2-CTA Cluster 协作模式下（如双 CTA 协同执行单条 2-CTA `tcgen05.mma`），TMEM 分配修饰符从 `cta_group::1` 切换为 `cta_group::2`。两者的行为差异总结如下：

| 对比维度 | `cta_group::1` | `cta_group::2` |
| --- | --- | --- |
| 参与主体 | 当前单个 CTA 内的 1 个 Warp | CTA Pair（配对双 CTA）中**每一侧各 1 个 Warp** |
| 跨 CTA 同步行为 | 仅本 CTA 内完成，无对端等待 | 先到达 `alloc` 或 `dealloc` 的一侧会阻塞等待对端（peer）CTA 到达 |
| 启动前提 | 本 CTA 独立运行即可 | 对端 CTA 必须已经启动且最终一定会参与配对协同指令 |
| 指令一致性约束 | Kernel 内所有带 `cta_group` 的 `tcgen05` 指令均须为 `::1` | Kernel 内所有带 `cta_group` 的 `tcgen05` 指令均须为 `::2`，**禁止混用** |

切记：同一个 Kernel 中绝不允许用 `cta_group::2` 分配 TMEM，却用 `cta_group::1` 形式的 `tcgen05.mma` 或 `tcgen05.commit` 去访问它；`cta_group` 修饰符必须在整个 Kernel 的 `tcgen05` 指令家族中保持严格一致。

## Warp 到 TMEM Lane 的硬连线访问分区

尽管整块 TMEM（128 Lanes × 已分配 Columns）在逻辑上归属于整个 CTA，但在硬件布线上，并非每个 Warp 都能通过 `tcgen05.ld` / `tcgen05.st` 读写全部 128 个 Lane。为了避免全交叉开关（full crossbar）带来的巨大面积与走线功耗开销，Blackwell 将一个 Warpgroup（4 个连续 Warp，共 128 线程）内的每个 Warp **硬连线绑定**到固定的 32-Lane 水平条带：

| Warpgroup 内的 Warp ID (`warp_id % 4`) | 可访问的 TMEM Lane 位置 | 可访问的 TMEM Column 位置 |
| --- | --- | --- |
| 0 | 0-31 | 全部已分配列（0 .. `n_cols - 1`） |
| 1 | 32-63 | 全部已分配列（0 .. `n_cols - 1`） |
| 2 | 64-95 | 全部已分配列（0 .. `n_cols - 1`） |
| 3 | 96-127 | 全部已分配列（0 .. `n_cols - 1`） |

我们可以用如下硬件物理分区图直观理解这一约束：

```text
                    TMEM Columns (0 ───────────────────────────► 511)
                  ┌─────────────────────────────────────────────────┐
  Lane   0 ..  31 │ ◄── Warp 0 (wg_warp_id == 0, 32 threads) ──►    │
                  ├─────────────────────────────────────────────────┤
  Lane  32 ..  63 │ ◄── Warp 1 (wg_warp_id == 1, 32 threads) ──►    │
                  ├─────────────────────────────────────────────────┤
  Lane  64 ..  95 │ ◄── Warp 2 (wg_warp_id == 2, 32 threads) ──►    │
                  ├─────────────────────────────────────────────────┤
  Lane  96 .. 127 │ ◄── Warp 3 (wg_warp_id == 3, 32 threads) ──►    │
                  └─────────────────────────────────────────────────┘
                   ▲ 4 个 Warp 各自全列覆盖，但 Lane 窗口互不重叠
```

这一硬件设计直接带来两个工程推论：
1. **“Warpgroup 读取 TMEM”的底层实质**：任何横跨 128 个 Lane 的累加器（例如 $128 \times N$ Tile），单靠一个 Warp 无法读全；必须由 Warpgroup 内的 4 个 Warp 并发执行各自窗口内的 `tcgen05.ld`，4 次 Warp 级访问拼合起来恰好完整覆盖 128 行。
2. **与 Warp Specialization 的天然契合**：决定访问窗口的是 **Warpgroup 内的相对 Warp ID**（即 `warp_id % 4`）。因此在一个包含多个 Warpgroup 的特化 Kernel 中（例如 Warpgroup 0 负责 Producer/MMA，Warpgroup 1 负责 Epilogue），Epilogue Warpgroup 的 Warp 4、5、6、7 分别对应 `warp_id % 4 = 0, 1, 2, 3`，天然具备对全部 128 个 TMEM Lane 的完整访问能力。

## `tcgen05.ld` 与 `tcgen05.st`：数据搬运、体积公式与 16-bit 打包

`tcgen05.ld` 负责将 TMEM 中的数据加载至通用寄存器，而 `tcgen05.st` 负责将寄存器中的数据写回 TMEM。二者都是 **Warp 级协同指令**：同一 Warp 内的全部 32 个线程必须执行同一条指令，并传入**相同的 TMEM 基地址操作数 `[taddr]`**。硬件内部自动依据每个线程的 `lane_id`（0..31），将目标区域内的 32-bit TMEM 单元精确路由到对应线程的寄存器列表中（或反之）。

下图展示了一个类似 m8n8 风格的寄存器片段（fragment）在 TMEM 与寄存器之间的双向映射。需要注意的是，这只是 `tcgen05.ld/st` 支持的局部映射模式之一；实际的数据量与映射形态由 `.shape`、`.num` 以及可选的 `.pack::16b` / `.unpack::16b` 共同决定。

![`tcgen05.ld` 将 TMEM 数据加载到寄存器片段中，`tcgen05.st` 则按相反方向写回](/assets/images/tcgen05_ldst.svg)

### 形状（`.shape`）与重复因子（`.num`）的通用体积推导

指令的数据搬运量完全由两个修饰符相乘决定：
- **`.shape`**（写作 `L x B`，如 `.16x128b` 或 `.32x32b`）：声明单次基础模式跨越的 TMEM Lane 数量 $L$，以及从每个参与 Lane 中读取的基础位宽 $B$（单位：bit）。
- **`.num`**（写作 `.xR`，如 `.x1`、`.x2`、`.x4`、`.x8` 等）：声明沿 Column 方向对该基础模式重复 $R$ 次。

以如下典型指令为例：

```text
tcgen05.ld.sync.aligned.16x128b.x4.b32
    {r0, r1, r2, r3, r4, r5, r6, r7}, [taddr]
```

下图从左到右将其数据搬运体积完全展开：左侧共有 16 条水平行，对应 16 个 TMEM Lane；每行包含 4 个蓝色数据组，对应 `.x4` 的 4 次重复；每个数据组由 4 个 32-bit 小单元格组成，对应 `.16x128b` 中的 $128\text{ bit} = 4 \times 32\text{ bit}$。

![每个 TMEM Lane 包含四个 128 位数据组，每个线程接收八个 32 位寄存器](/assets/images/tcgen05_ldst_lane_register_volume_en.svg)

由此可以直接推导出通用计算公式。因为每个 TMEM 单元宽 32 bit，且一个 Warp 恒定包含 32 个线程：

$$N_{\text{cells}} = L \times R \times \frac{B}{32}$$

$$N_{\text{regs/thread}} = \frac{N_{\text{cells}}}{32} = \frac{L \times B \times R}{1024}$$

代入 `.16x128b.x4`（$L=16, B=128, R=4$），即可得到原文中的精确核算过程：

```text
16 lanes × 4 groups/lane × 4 cells/group
    = 256 32-bit TMEM cells
```

右侧 32 个方框代表 Warp 中的 32 个线程，每个线程各自接收 `r0-r7` 共 8 个 32 位寄存器：

```text
256 cells / 32 threads = 8 32-bit registers/thread
```

`tcgen05.st` 沿相反方向搬运完全相同的数据体积。需要特别强调的是：**上述体积图示只统计总单元数与每线程寄存器数；具体哪一个 `(TLane, TCol)` 单元格落入哪一个线程的哪一个寄存器槽位，仍由该 `.shape` 对应的片段映射规则决定。**

如果将 `.x4` 改为 `.x1`，每个 Lane 只剩 1 个 128-bit 组，搬运总量降为 `16 × 1 × 4 = 64` 个单元，每线程仅需 $64 / 32 = 2$ 个 32 位寄存器。下表汇总了 `.16x128b` 系列及常见 `.32x32b` 形式的寄存器开销对比：

| 指令形式 | 参与 Lane 数 ($L$) | 单 Lane 数据量 ($B \times R$) | 跨越 TMEM 列数 | 总 32-bit 单元数 | 每线程 32-bit 寄存器数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `.16x128b.x1` | 16 | 128 bits | 4 | 64 | 2 |
| `.16x128b.x2` | 16 | 256 bits | 8 | 128 | 4 |
| `.16x128b.x4` | 16 | 512 bits | 16 | 256 | 8 |
| `.16x128b.x8` | 16 | 1024 bits | 32 | 512 | 16 |
| `.32x32b.x1`（补充参考） | 32 | 32 bits | 1 | 32 | 1 |
| `.32x32b.x4`（补充参考） | 32 | 128 bits | 4 | 128 | 4 |
| `.32x32b.x8`（补充参考） | 32 | 256 bits | 8 | 256 | 8 |

<div class="callout" markdown="1">
**区分两种“Shape”：硬件通路形态 vs 逻辑矩阵形态**

`tcgen05.ld/st` 的 `.shape`（如 `.16x128b`、`.32x32b`）描述的是**硬件层面 TMEM 与寄存器文件之间的数据搬运几何形状**，而 `tcgen05.mma` 的 $M \times N \times K$ 形状描述的是**数学层面矩阵乘法的逻辑维度**。不要将二者混为一谈；至于加载进寄存器的 `r0..r7` 如何还原回矩阵 $D[m, n]$ 的逻辑元素，需结合《跨代 GPU 的 Tensor Core 操作数布局》一章中的寄存器片段映射来解读。
</div>

### 16 位数据的打包（`.pack::16b`）与解包（`.unpack::16b`）

TMEM 的每一个存储单元与 `tcgen05.ld/st` 的每一个寄存器操作数都是 32 位的。然而当 Kernel 需要在 TMEM 中存储或读取 16 位数据类型（如 FP16/BF16 累加器或中间特征）时，硬件提供了在线打包与解包修饰符：

```text
  TMEM 相邻两列（每单元低 16 位有效）                  线程 32-bit 寄存器
 ┌───────────────┬───────────────┐                 ┌───────────────┬───────────────┐
 │  Col c (低16b) │ Col c+1 (低16b)│ ── ld.pack::16b ──► │  高16b (c+1)  │   低16b (c)   │
 └───────────────┴───────────────┘ ◄─ st.unpack::16b ── └───────────────┴───────────────┘
```

- **`tcgen05.ld` + `.pack::16b`**：从相邻两个 TMEM 列中各取 16 位数据，紧致打包进**同一个 32 位寄存器**中。这使得 32-bit 寄存器需求量减半，且打包结果可直接喂给半精度 SIMD 向量指令（如 `fma.rn.f16x2` / `add.bf16x2`）。
- **`tcgen05.st` + `.unpack::16b`**：反向操作，将一个 32 位寄存器拆分为两个 16 位数据片段，分别写回相邻的两个 TMEM 列。

务必牢记：**打包与解包仅改变数据在 TMEM ↔ RMEM 传输路径上的组织格式，绝不改变 TMEM 的硬件分配规则**——分配单位依然是 Column，且每列依然包含全部 128 个 Lane。

## 异步执行模型、等待指令与跨线程内存序

与 TMA 和 `tcgen05.mma` 一样，`tcgen05.ld` 和 `tcgen05.st` 都是 **异步发射（asynchronous）** 的。指令发射后控制流立即继续往下执行，硬件在后台完成 TMEM 与寄存器之间的数据搬运。因此必须通过显式等待与内存栅栏保护数据依赖：

1. **读后使用（RAW，针对 `tcgen05.ld`）**：在读取目标寄存器 `{r0, ...}` 之前，必须先执行 **`tcgen05.wait::ld`**。该指令阻塞当前线程，直到该线程此前发射的所有 `tcgen05.ld` 全部把数据落盘到寄存器中。
2. **写后复用（WAR/WAW，针对 `tcgen05.st`）**：在依赖 TMEM 写入完成（或准备复用被写入的 TMEM 单元）之前，必须先执行 **`tcgen05.wait::st`**。该指令等待当前线程此前发射的所有 `tcgen05.st` 全部完成。
3. **跨线程 / 跨 Warp 消费（Ordering）**：`tcgen05.wait::ld` 与 `tcgen05.wait::st` 仅提供**单线程内的完成保证**。如果某个 Warp 通过 `tcgen05.st` 写入数据后要交给另一个 Warp（或交给异步 `tcgen05.mma`）消费，仅做 `wait::st` 远远不够——Kernel 必须额外插入**线程同步**（如 `bar.sync` / `mbarrier`）以及恰当的 **`tcgen05.fence`**，才能在硬件内存模型中建立跨线程的可见性顺序。

为了建立完整的全局视角，下表汇总了 Blackwell 中所有直接读写 TMEM 的三大指令族及其完成同步机制：

| 指令族 | 数据流向 | 典型用途 | 完成等待与同步机制 |
| --- | --- | --- | --- |
| `tcgen05.mma` | SMEM/TMEM → TMEM | 异步矩阵乘累加 | `tcgen05.commit` 绑定 `mbarrier`（异步到达计数） |
| `tcgen05.cp` | SMEM → TMEM | 块缩放 MMA 搬运缩放因子（详见前两章） | 独立形状集 + `tcgen05.commit` 绑定 `mbarrier` |
| `tcgen05.ld` / `tcgen05.st` | TMEM ↔ RMEM | Epilogue 读出累加器 / 手动初始化或写回 TMEM | 本线程用 `tcgen05.wait::ld` / `tcgen05.wait::st`；跨线程需叠加 `tcgen05.fence` + 同步 |

## TMEM Kernel 审查四步清单

在阅读、调试或自己编写使用 TMEM 的 Blackwell Kernel 时，可以严格按照以下四个检查点依次核验，将资源生命周期、硬件布局与同步协议闭环打通：

| 检查顺序 | 核心核验问题 | 常见踩坑与排查要点 |
| :---: | --- | --- |
| **1. 生命周期** | 分配和释放了多少列？顺序是否合规？ | 列数是否为 `{32, 64, 128, 256, 512}`？多次分配是否满足单调非递增？是否由完整 Warp 调用 `alloc`（无 `lane_id == 0`）？释放前是否已 `relinquish_alloc_permit` 且排空全部异步操作？`cta_group` 修饰符是否全 Kernel 统一？ |
| **2. Lane 窗口** | 当前 Warp 有权访问哪 32 个 TMEM Lane？ | 核对 `warp_id % 4` 与 `[taddr]` 的高 16 位 Lane 偏移是否落在所属窗口（0-31 / 32-63 / 64-95 / 96-127）内；读取 128 行累加器是否由完整 Warpgroup 的 4 个 Warp 协同完成？ |
| **3. 寄存器预算** | 每条 `ld/st` 的 `.shape` 和 `.num` 产生多少寄存器？ | 套用公式 $N_{\text{regs/thread}} = (L \times B \times R)/1024$ 核算单条指令寄存器数，防止 Epilogue 一次性加载过多列导致 Register Spilling；若为 16-bit 数据确认是否正确使用 `.pack::16b` / `.unpack::16b`。 |
| **4. 异步完成** | 对应的异步读写与跨线程定序是否完备？ | 使用 `ld` 结果前是否有 `tcgen05.wait::ld`？复用 `st` 目标 TMEM 前是否有 `tcgen05.wait::st`？跨 Warp/MMA 交互前是否兼具 `tcgen05.fence` 与 `bar.sync`/`mbarrier`？ |

---

## 深度推导与自测思考题

{% details 思考题 1：Persistent GEMM 的 TMEM 容量与多缓冲分配规划 %}
**题目**：假设你正在 Blackwell 上设计一个 Block-Scaled FP4 Persistent GEMM Kernel，每个 CTA 的主累加器 Tile 尺寸为 $128 \times 128$（FP32），希望采用 **2 级累加器双缓冲**（Ping-Pong），同时还需要在 TMEM 中额外存放块缩放因子（Scale Factors），估算占用 64 列 TMEM。
1. 单个 CTA 总共需要多少列 TMEM？是否超出 256 KB/SM 上限？
2. 如果你计划通过两次 `tcgen05.alloc` 分别申请缩放因子区和累加器区，应该先申请哪一块？为什么？或者有没有更优的单次分配方案？

**解答**：
1. **容量核算**：
   - 每份 $128 \times 128$ FP32 累加器对应 `128 Lanes × 128 Columns`，占 **128 列**（$128 \times 128 \times 4\text{ B} = 64\text{ KB}$）。
   - 2 级累加器双缓冲共需 $2 \times 128 = \mathbf{256\text{ 列}}$（128 KB）。
   - 加上缩放因子区 64 列（32 KB），总需求为 $256 + 64 = \mathbf{320\text{ 列}}$（160 KB），**没有超出**单 SM 512 列（256 KB）上限。
2. **分配顺序与工程最优解**：
   - **若分两次调用 `tcgen05.alloc`**：受限于**单调非递增列数规则**，必须**先申请 256 列（累加器双缓冲），再申请 64 列（缩放因子）**；若先申请 64 列再申请 256 列则直接违反硬件约束（非法）。
   - **更优的工程方案**：注意到 $320$ 列不是 2 的幂，如果一次直接申请 512 列会浪费 192 列（导致同一 SM 无法再驻留第二个 CTA）；而分两次按 `256 -> 64` 顺序申请，不仅严格合规，还将单 CTA 占用控制在 320 列。更进一步，如果在 `cta_group::1` 下不需要第二个 CTA 共享同一 SM，直接一次性 `alloc(512)` 并在逻辑上通过基址加列偏移 `tmem_addr[0] + col_offset` 切分出 `[0..127]`（累加器 0）、`[128..255]`（累加器 1）和 `[256..319]`（缩放因子），可省去多次 `alloc/dealloc` 的同步与状态管理开销。
{% enddetails %}

{% details 思考题 2：Epilogue 分块流水线与寄存器峰值核算 %}
**题目**：一个 Epilogue Warpgroup（4 个 Warp）需要将 TMEM 中一个 $128 \times 128$ FP32 累加器全部读出到寄存器，执行偏置加和与 BF16 类型转换后写回 SMEM。
1. 如果每个 Warp 企图用两条 `.16x128b.x8` 指令覆盖其 32-Lane 窗口内的 32 列，单次操作（同时读完 32 列 × 32 行）需要每个线程消耗多少个 32-bit 寄存器？如果试图一次性将全部 128 列读入寄存器，每线程需要多少个 32-bit 寄存器？
2. 为什么实际高性能 Kernel 的 Epilogue 通常把 128 列拆成 4 个或 8 个子块（如每次读 16 列或 32 列），配合 `tcgen05.wait::ld` 循环写回 SMEM？

**解答**：
1. **寄存器峰值推导**：
   - 每个 Warp 负责 32 个 Lane。对于单条 `.16x128b.x8` 指令，套用公式：
     $$N_{\text{regs/thread}} = \frac{16 \times 128 \times 8}{1024} = 16\text{ regs/thread}$$
     它覆盖 16 个 Lane × $(8 \times 4 = 32)$ 列。
   - 要覆盖该 Warp 窗口内的全部 32 个 Lane × 32 列，需要 2 条 `.16x128b.x8` 指令（分别以 `lane_offset = 0` 和 `lane_offset = 16` 发射），合计消耗 $2 \times 16 = \mathbf{32\text{ 个 32-bit 寄存器/线程}}$（验算：$32\text{ Lanes} \times 32\text{ Cols} / 32\text{ threads} = 32$）。
   - 如果一次性读出全部 128 列，每线程将消耗 $4 \times 32 = \mathbf{128\text{ 个 32-bit 寄存器/线程}}$，这会吃掉该线程一半以上的寄存器上限（255），再加上转换后的 BF16 寄存器、SMEM 地址指针和循环变量，极易触发 Register Spilling，严重拖慢 Epilogue。
2. **分块流水线（Sub-tile Epilogue）的工程优势**：
   - 将 128 列拆分为 4 个 32 列（或 8 个 16 列）子块逐块循环：每次仅用 16～32 个寄存器执行 `tcgen05.ld` → `tcgen05.wait::ld` → FP32 转 BF16 → `stmatrix` 写入 SMEM → TMA Store 异步回写 GMEM。
   - 这样既把 Epilogue Warp 的寄存器峰值压缩在极低水平（为 SM 上并发的其他 Warp 留出充足 RMEM），又让 TMEM 读延迟、类型转换算术延迟与 TMA 回写延迟充分重叠，这正是 TMEM 将累加器从 RMEM 解耦后释放出的核心调度红利。
{% enddetails %}

{% details 思考题 3：TMEM Kernel 经典 Bug 排查（Bug Hunt） %}
**题目**：阅读下面这段存在多处严重缺陷的 TIRx 伪代码，找出其中 **4 个独立错误** 并逐一给出修复方案：

```python
if warp_id == 0 and lane_id == 0:
    T.ptx.tcgen05.alloc.cta_group__1.sync.aligned.shared__cta.b32(
        tmem_addr.ptr_to([0]), 128
    )

# 其他 Warp 紧接着直接读取 tmem_addr[0] 发起 tcgen05.ld
taddr = tmem_addr[0] + ((warp_id % 4) * 32 << 16)
tcgen05.ld.sync.aligned.16x128b.x4.b32 {r0..r7}, [taddr]
r0 = r0 + bias  # 立即使用加载结果

if warp_id == 0:
    T.ptx.tcgen05.dealloc.cta_group__1.sync.aligned.b32(tmem_addr[0], 128)
```

**解答**：
这段代码集中暴露了 TMEM 编程中最常见的 4 类致命错误：
1. **错误 1：单线程调用 Warp 协同指令 `tcgen05.alloc`**。`if warp_id == 0 and lane_id == 0` 屏蔽了 Warp 0 中其余 31 个线程，违反 `.sync.aligned` 的全 Warp 协同要求。**修复**：删去 `and lane_id == 0`，改为 `if warp_id == 0:`。
2. **错误 2：分配后缺少栅栏与 CTA 同步**。Warp 0 将基地址写入 SMEM 的 `tmem_addr[0]` 后，其他 Warp 立即读取会产生竞态条件（读到未初始化的脏值）。**修复**：在 `tcgen05.alloc` 之后、其他 Warp 读取 `tmem_addr[0]` 之前插入恰当的 fence 与 CTA 级同步（如 `bar.sync` / `__syncthreads()`）。
3. **错误 3：`tcgen05.ld` 后未等待即使用目标寄存器**。`tcgen05.ld` 是异步指令，紧接着执行 `r0 = r0 + bias` 会读到尚未写回的旧寄存器值。**修复**：在 `r0 = r0 + bias` 之前插入 `tcgen05.wait::ld`。
4. **错误 4：释放前既未等待异步操作排空与全 CTA 同步，也遗漏了 `relinquish_alloc_permit`**。Warp 0 在其他 Warp 尚未完成 `tcgen05.ld` 时就直接 `dealloc` 会破坏正在进行的访存，且释放流程缺少放弃分配许可步骤。**修复**：先等待所有访问 TMEM 的异步操作完成并执行 CTA 同步，随后在 `if warp_id == 0:` 中先调用 `tcgen05.relinquish_alloc_permit.cta_group__1.sync.aligned()`，再调用 `tcgen05.dealloc`。
{% enddetails %}
