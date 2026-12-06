<div class="callout" markdown="1">
**本章概览**

- TMA（Tensor Memory Accelerator，张量内存加速器）可在全局内存与共享内存之间异步搬运分块（Tile）。Warp 中仅需一条线程发射指令，其余地址计算与数据传输均由硬件完成。
- 张量映射描述符（Tensor Map Descriptor）描述了全局张量的形状、各维步长（Strides）、分块形状以及 Swizzle 模式。TMA 指令则提供当前分块的起始坐标与共享内存地址。在执行加载时，TMA 可在写入共享内存的过程中直接应用 Swizzle，使分块落地时即符合后续 MMA 指令所要求的物理布局。
- TMA 加载与 TMA 存储采用不同的完成同步机制：加载通过 `mbarrier` 追踪已传输的字节数；存储则通过提交组（Commit Group）与等待组（Wait Group）来判断源缓冲区何时可以安全复用。
</div>

先从 GEMM 主循环中最常见的场景说起。当 Tensor Core 正在计算第 $k$ 个分块时，下一批 A 和 B 分块必须在当前计算结束前送达共享内存。如果数据未能按时到达，Tensor Core 就不得不停下来等待，流水线中便会出现**气泡（bubble）**——即计算单元因等待数据而处于空闲状态的时段。

搬运这些分块的一种方式是让多条线程协作完成：每条线程分别计算各自的全局内存地址与共享内存地址，然后执行相应的加载和存储指令。张量内存加速器（Tensor Memory Accelerator，简称 TMA）提供了另一条路径：仅由一条线程提交整块分块的拷贝请求，剩余的地址计算与数据搬运全部交由专用的 TMA 硬件引擎完成。

TMA 还可以在写入共享内存的同时应用 Swizzle，使分块在落地时直接处于后续 MMA 所需的物理布局。原版教材中的交互示意图展示了这一路径：左侧的全局张量包含 `16x128` 个 `fp16` 元素，蓝色矩形框选出一个 `8x64` 的分块；右侧展示了该分块经 TMA 写入共享内存后的物理排列。每个单元格代表 8 个连续的 `fp16` 数值，即 16 字节。切换 Swizzle 模式即可对比线性布局与 128 字节 Swizzle 布局。

<div class="callout" markdown="1">
**原版交互演示：TMA（张量内存加速器）写入布局**

在线交互图可前往原版教材查看：[tma_intro.html（MLC.AI 原版交互演示）↗](https://mlc.ai/modern-gpu-programming-for-mlsys/demo/tma_intro.html)。

*操作提示：将鼠标悬停在左侧任意源单元格上，即可查看其在共享内存中的物理目标位置；切换 `None` 与 `128B` 模式可对比线性布局与 128 字节 Swizzle 布局。*
</div>

## 单线程如何描述整个分块

发射 TMA 拷贝的线程并不会遍历分块中的每一个元素，它只需向硬件提供两类信息。

第一类信息是**张量映射描述符（Tensor Map Descriptor）**。它记录了全局张量的元素数据类型、各个维度的形状与步长、单次拷贝的分块形状，以及写入共享内存时要应用的 Swizzle 模式。同一个描述符通常可以在大量分块拷贝之间重复使用。

第二类信息则专属于当前这一次拷贝：分块在全局张量中的起始坐标，以及它在共享内存中的目标地址。一个很实用的区分方式是：描述符回答的是“这个张量是如何组织的？”，而指令参数回答的是“本次拷贝从哪里开始，应当写入何处？”。

在发射 TMA 指令时，Warp 依然遵循 SIMT 执行模型：只有被选中的那一条线程参与该指令，Warp 中的其余线程会被屏蔽（masked off）。不过这种状态仅持续到拷贝请求提交完毕为止。随后，TMA 引擎会异步执行数据搬运，发射该指令的 Warp 以及 CTA 内的其他 Warp 可以立即继续执行别的工作。在消费者读取目标分块之前，必须先等待此次传输完成。

## TMA 如何写入 Swizzle 布局

回到前面的交互示意图，先选择 `None` 模式。此时每一行按原始顺序写入共享内存，因此逻辑扇区 `c` 仍然落在物理扇区 `c`。

接着选择 `128B` 模式。图中每一行包含 8 个 16 字节扇区，总计恰好 128 字节。在这个简化且对齐的示例中，第 `row` 行的逻辑扇区 `col` 会被写入如下物理位置：

```text
physical_sector = col XOR row
```

这样一来，属于同一逻辑列的扇区在不同行中会落到不同的物理位置上，从而大幅降低跨行访问集中命中同一批共享内存 Bank 的概率。TMA 引擎会在写入分块的同时自动执行这一地址变换，发射指令的线程无需自行计算每一个经过 Swizzle 后的地址。

Swizzle 改变的只是分块的物理排列方式，而非其逻辑内容。TMA 描述符、共享内存分块布局以及后续的 MMA 指令，三者必须描述完全一致的物理排列（参见第 3 章关于数据布局与 Swizzling 的讨论）。如果 TMA 按 128 字节 Swizzle 写入数据，而 MMA 却按线性布局去读取，那么字节虽然已经到达共享内存，但 Tensor Core 会将它们错误地解析为不对应的矩阵元素。

## 使用 3D TMA 搬运多个 Swizzle 原子

`SWIZZLE_128B` 使用一个 `8 行 × 128 字节` 的重复单元，称为 **Swizzle 原子（swizzle atom）**。地址重映射仅发生在单个原子内部，因此 TMA 拷贝盒（TMA box）最内层连续维度的字节宽度不能超过 128 字节。对于 `fp16` 类型，128 字节恰好容纳 64 个元素。

现在考虑一个 `16x128` 的 `fp16` 矩阵切片。每一行包含 128 个 `fp16` 数值，即 256 字节，因此整行无法直接作为 128 字节 Swizzle 原子的一行。为了使用 `SWIZZLE_128B`，需要将每一行拆分为两组，每组包含 64 个 `fp16` 数值：

```text
group 0: columns 0-63    = 128 bytes
group 1: columns 64-127  = 128 bytes
```

对于切片内的列坐标 `j`，定义如下映射：

```text
group = j // 64
col   = j % 64

global[row, j] = global3[group, row, col]
```

同一份数据由此获得了三维的 `(group=2, row=16, col=64)` 视图。这种重塑（reshape）仅仅改变了张量映射描述符解释坐标的方式，并不需要提前在全局内存中搬动数据。加入 `group` 维度之后，最内层的 `col` 维度包含 64 个 `fp16` 数值，从而满足了 128 字节的上限约束。

原版教材中的第二幅交互示意图描绘了这一过程：左侧是一个完整的 `16x256` 全局矩阵，每个单元格代表一个 16 字节扇区（即 8 个 `fp16` 数值），蓝色区域选中其中一个 `16x128` 切片。单次 3D TMA 拷贝会将其两个分组分别写入右侧共享内存中的 `g0` 和 `g1`。

每个分组包含 16 行，而一个 Swizzle 原子只有 8 行，因此 `g0` 和 `g1` 各自包含两个原子：第 0–7 行构成第一个原子，第 8–15 行构成第二个原子，整个切片总共包含四个原子。在启用 `128B` 模式时，TMA 在每个原子内部按照 `physical_sector = logical_sector XOR (row % 8)` 重排各个扇区。

<div class="callout" markdown="1">
**原版交互演示：使用 3D TMA 搬运多个 Swizzle 原子**

在线交互图可前往原版教材查看：[tma_3d.html（MLC.AI 原版交互演示）↗](https://mlc.ai/modern-gpu-programming-for-mlsys/demo/tma_3d.html)。

*操作提示：切换 `Col offset` 可选择原矩阵的前 128 列或后 128 列。将鼠标悬停在蓝色区域的任意单元格上，可查看其对应的 16 字节扇区在共享内存中的物理落点。*
</div>

### 128 字节 Swizzle 与行布局

`SWIZZLE_128B` 始终在 128 字节的跨度（span）内重排数据。图中每个扇区为 16 字节，因此一个 Swizzle 跨度始终包含 8 个扇区。即便一个逻辑行包含 16 个扇区，硬件也不会把整行当作一个 256 字节的 Swizzle 单元来处理。真正关键的区别在于这两个 128 字节跨度在内存中如何排布，而不是 Swizzle 本身是否以 8 个扇区为一组。

考虑一个 `16x16` 的扇区网格，每一行包含 16 个扇区，即 256 字节。从连续 8 行中读取同一个扇区列，会产生 8 次并行的 16 字节访问，每次访问跨越 4 个相邻的共享内存 Bank。为了便于观察访问模式，可以将全部 32 个 Bank 划分为 8 个 Bank 扇区（Bank Sector），记为 `S0` 到 `S7`。

如果保留普通的 256 字节行步长，相邻逻辑行的起始位置会相隔两个 128 字节跨度。令 `span = col // 8` 且 `local_col = col % 8`，则最终命中的 Bank 扇区为：

```text
bank_sector = local_col XOR ((2*row + span) % 8)
```

在连续 8 行上，该表达式只会产生 4 个互不相同的 Bank 扇区，每个扇区被访问两次，从而形成 2 路 Bank 冲突（2-way conflict）。这里展示该布局是为了说明行步长对冲突的影响——由于其最内层维度为 256 字节，它实际上并不能作为单个 `SWIZZLE_128B` TMA 拷贝盒来使用。

而将逻辑坐标改写为 `(group, row, local_col)` 后，每个分组包含 8 个扇区，同一分组内相邻两行之间恰好相隔 128 字节。此时命中的 Bank 扇区变为：

```text
bank_sector = local_col XOR (row % 8)
```

这 8 行现在分别命中 8 个互不相同的 Bank 扇区，因此所有访问都可以完全并行执行。

原版教材中的第三幅交互示意图对比了这两种行布局：选择 `128B groups` 会将两个跨度显式排布为 `g0` 和 `g1`；选择 `256B stride` 则保留原始行步长，而 Swizzle 仍然只在每个 128 字节跨度内部重排数据。带黑色边框的单元格标示出所选列在 Swizzle 布局中的落点，下方汇总栏报告这些访问所命中的 Bank 扇区。改变 `dtype` 只会影响每个扇区容纳的元素个数，而不会改变地址映射本身。

<div class="callout" markdown="1">
**原版交互演示：128 字节分组如何消除 Bank 冲突**

在线交互图可前往原版教材查看：[tiling_constraint.html（MLC.AI 原版交互演示）↗](https://mlc.ai/modern-gpu-programming-for-mlsys/demo/tiling_constraint.html)。

*操作提示：切换行布局（`128B groups` 与 `256B stride`），随后选择某一列以及连续 8 行，即可对比 128 字节分组与 256 字节行步长下的 Bank 扇区使用情况。*
</div>

在选择 Swizzle 模式时，TMA 拷贝盒的最内层连续维度不能超过对应模式的 Swizzle 宽度。例如，`SWIZZLE_128B` 要求该维度至多为 128 字节。如果数据宽度窄于所选的 Swizzle 宽度，共享内存分配仍然必须预留完整的 Swizzle 宽度。因此，Kernel 应当同时结合自身的分块宽度与访存模式，在 128 字节、64 字节和 32 字节三种模式之间做出选择（参见第 3 章关于数据布局的讨论）。

## 如何等待 TMA 加载完成

TMA 加载是异步执行的。发射指令只是启动了传输，消费者此时还不能读取目标分块。TMA 通过 `mbarrier` 来完成这一交接过程：生产者告知屏障当前阶段需要预期接收多少字节，TMA 引擎在写完这些字节后更新该屏障，消费者则等待该屏障阶段（phase）完成。

`mbarrier` 的一个阶段同时追踪两项计数：**到达计数（arrival count）**和**待完成事务字节计数（pending transaction-byte count）**。只有当两者都归零时，当前阶段才算完成。

看一个具体例子。假设某个 Kernel 加载两个操作数分块 A 和 B，每个分块大小为 `2048 bytes`，并将这两次拷贝关联到同一个 `mbarrier`。该阶段需要等待的总字节数为：

```text
2048 + 2048 = 4096 bytes
```

假设该屏障初始化时的预期到达计数为 1。发射拷贝的线程将两次 TMA 加载关联到该屏障，并执行 `mbarrier.arrive.expect_tx(4096)`。这一操作既完成了该线程的 1 次到达，又将待完成字节计数设为 4096：

```text
after expect_tx:       arrival count = 0, pending bytes = 4096
after TMA completes:   arrival count = 0, pending bytes = 0
```

随着每一次 TMA 拷贝完成，硬件引擎会执行一次 `complete-tx` 更新，从屏障中扣减对应的字节数。消费者通过 `try_wait(phase)` 进行等待。只有当两次拷贝全部完成、累计写满 4096 字节、待完成计数归零之后，消费者才能安全地读取 A 和 B 分块。下图按时间顺序展示了这一同步交接过程。

![TMA 加载同步流程：单个线程发射拷贝并注册预期字节数，TMA 引擎在传输完数据后更新 mbarrier，消费者等待该阶段完成后读取数据](/assets/images/tma_sync_flow.svg)

## 如何等待 TMA 存储完成

TMA 存储的数据流动方向正好相反，是从共享内存写回全局内存。同步问题也随之改变：对于加载操作，消费者需要知道目标分块何时可读；而对于存储操作，生产者需要知道源缓冲区何时可以安全复用。

例如，假设 Epilogue 已经把输出分块写入共享内存缓冲区 `Dsmem`，随后启动了一次 TMA 存储将其写回全局矩阵 `D`。此时 Kernel 不能立刻覆写 `Dsmem`，否则 TMA 引擎可能会读到下一次迭代写入的新数据。存储路径使用**批量异步组（bulk async group）**来完成同步：

```text
issue one or more TMA stores
cp.async.bulk.commit_group
cp.async.bulk.wait_group 0
reuse Dsmem
```

`commit_group` 会将此前所有已发射但尚未提交的 TMA 存储打包为一个批量异步组。`wait_group 0` 则阻塞等待，直到所有已提交的组全部完成。只有在该指令返回之后，Kernel 才能安全地复用 `Dsmem`。

因此，两条路径的同步机制可以归纳区分如下：

```text
TMA load:  consumer waits for data through an mbarrier with byte tracking
TMA store: producer waits for source reuse through a commit group and wait group
```

## 将 TMA 接入流水线

TMA 确实减少了拷贝指令的数量，但它带来的更大收益在于能够将**数据搬运与计算重叠起来**。以双阶段（two stages）共享内存缓冲为例：

```text
time t:    MMA reads stage 0    TMA fills stage 1
time t+1:  MMA reads stage 1    TMA fills stage 0
```

当 Tensor Core 读取阶段 0（stage 0）的数据进行计算时，TMA 同时将下一个分块填充到阶段 1（stage 1）。在下一次迭代中，两个阶段互换角色。在 MMA 读取某个阶段之前，它必须等待对应的 TMA 加载完成；而在 TMA 覆写某个阶段之前，Kernel 也必须确认上一次计算已经不再使用该阶段中的数据。

TMA 负责执行异步传输，屏障负责将每个阶段从生产者安全移交给消费者。两者协同工作，使得等待未来数据的时间得以隐藏在当前分块的计算过程之中。
