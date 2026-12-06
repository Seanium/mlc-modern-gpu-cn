<div class="callout" markdown="1">
**本章概览**

- TMEM（Tensor Memory，张量内存）是一个具有 Lane（行通道）和 Column（列）两个坐标维度的二维地址空间，沿 Column 维度进行动态分配。`tcgen05.alloc` 用于申请空间，`tcgen05.dealloc` 用于释放空间，而 `tcgen05.relinquish_alloc_permit` 用于放弃继续申请分配的权限。
- `tcgen05.ld` 与 `tcgen05.st` 均为 Warp 级协同（warp-collective）指令。Warp 在其所属 Warpgroup 内的编号决定了它能够访问哪 32 个 TMEM Lane 位置，而 `.shape` 与 `.num` 则决定了单条指令搬运的数据量以及每个线程使用的寄存器数量。
- TMEM 的加载与存储操作均为异步执行。在使用加载指令产生的寄存器之前，必须先执行 `tcgen05.wait::ld`；在复用存储指令所触及的 TMEM 位置之前，必须先执行 `tcgen05.wait::st`。
</div>

前面几章已经从多个角度介绍过 TMEM。《数据布局及其表示法》一章解释了 `TLane` 与 `TCol` 坐标轴以及二维布局；《跨代 GPU 的 Tensor Core 操作数布局》一章追踪了累加器与缩放因子（scale factor）的数据通路；随后，《Blackwell Tensor Core》一章展示了 `tcgen05.mma` 如何将其计算结果映射到 TMEM 中。

我们首先回顾一下 TMEM 的物理结构。PTX 将它的两个地址坐标称为 Lane 和 Column；在 TIRx 布局表示法中，对应的坐标轴分别是 `TLane` 和 `TCol`。需要注意的是，TMEM Lane 是一个地址坐标，而非线程的 lane ID。

每个 CTA 沿 Lane 维度拥有 128 个位置，沿 Column 维度最多拥有 512 个位置。每个 `(Lane, Column)` 存储单元（cell）宽 32 位。分配 TMEM 意味着沿 Column 维度预留一段连续范围，而每一个被分配的列都自动包含全部 128 个 Lane 位置。

![TMEM 是一个包含 128 个 Lane 位置与最多 512 个 Column 位置的二维地址空间](/assets/images/tmem_grid.png)

本章重点关注剩余的两个实践问题：Kernel 如何分配与释放 TMEM，以及其中的 Warp 如何使用 `tcgen05.ld` 和 `tcgen05.st` 访问这块存储空间。

## TMEM 的分配生命周期

TMEM 采用动态分配机制。`tcgen05.alloc` 沿 Column 维度预留空间，合法的列数 `n_cols` 取值为 32、64、128、256 或 512。每分配一列，都会同时预留该列下的全部 128 个 Lane 位置。

后续的 TIRx Kernel 中会出现如下模式：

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

`tmem_addr` 是 SMEM 中的一个 32 位槽位。当 `tcgen05.alloc` 执行成功时，它会将所分配 TMEM 区域的基地址写入该槽位。由于该指令可能需要等待空闲的 TMEM 列变为可用，因此它是一条阻塞式（blocking）指令。

这里的 `warp_id == 0` 选中了整个 Warp 0。`tcgen05.alloc` 是一条 Warp 级协同指令：该 Warp 内的全部 32 个线程必须以相同的 `n_cols` 参数共同执行它。切勿额外添加 `lane_id == 0` 条件而将其变为单线程操作。在其他 Warp 读取 `tmem_addr` 之前，Kernel 还必须使用恰当的内存栅栏（fence）和 CTA 级同步，确保分配结果在整个 CTA 范围内可见。

一旦拿到基地址，TIRx 就可以在这片已分配的区域上声明一个 TMEM 缓冲区：

```python
tmem = T.cuda.decl_tmem(tmem_addr[0], ty_args=[T.Tensor(
    (128, 256), "float32", scope="tmem",
    layout=TileLayout(S[(128, 256) : (1@TLane, 1@TCol)]),
)])
```

`T.cuda.decl_tmem` 将张量视图绑定到 `tcgen05.alloc` 返回的基地址上。其中的布局（layout）负责将逻辑坐标 `(m, n)` 映射到 TMEM 的 `TLane` 和 `TCol`。后续代码可以直接通过 `tmem[m, n]` 引用逻辑元素，而底层硬件坐标的换算则交由布局自动处理。

### 分配大小限制

如果单个 CTA 按程序顺序执行多次分配，后续分配请求的列数不能超过先前任何一次分配的列数。例如：

```text
256 columns -> 128 columns   valid
128 columns -> 256 columns   invalid
```

因此，Kernel 在设计分配序列时必须提前确定其最大的 TMEM 容量需求，而不能在之后尝试扩大分配规模。

当不再需要这块存储空间时，Kernel 需要执行以下两个操作：

```python
if warp_id == 0:
    T.ptx.tcgen05.relinquish_alloc_permit.cta_group__1.sync.aligned()
    T.ptx.tcgen05.dealloc.cta_group__1.sync.aligned.b32(tmem_addr[0], 256)
```

`tcgen05.relinquish_alloc_permit` 首先声明该 CTA 不会再进行任何进一步的 TMEM 分配；该指令执行之后，此 CTA 便不能再次调用 `tcgen05.alloc`。随后，`tcgen05.dealloc` 释放先前分配的列。在 Kernel 退出之前，每一次 TMEM 分配都必须被显式释放。而在清理流程开始之前，Kernel 必须确保所有触及该 TMEM 区域的异步 MMA、加载、存储及其他操作均已全部完成。

### 使用 `cta_group::2` 进行分配

`cta_group::1` 仅涉及当前 CTA，因此由该 CTA 内的一个 Warp 执行分配与释放即可。而在使用 `cta_group::2` 时，配对 CTA（CTA pair）两侧必须各有一个 Warp 执行相同的 `tcgen05.alloc` 或 `tcgen05.dealloc`；先到达的一侧可能会等待其对端（peer）CTA。

因此，对端 CTA 必须已经启动，并且最终会参与这些协同操作。此外，在同一个 Kernel 内，所有带有 `cta_group` 修饰符的 `tcgen05` 指令都必须使用相同的取值。Kernel 不能用 `cta_group::2` 分配 TMEM，然后再用 `cta_group::1` 形式的 `tcgen05.mma` 或 `tcgen05.commit` 去访问它。

## 每个 Warp 可访问的 TMEM Lane 范围

虽然 TMEM 归属于整个 CTA，但 `tcgen05.ld` 和 `tcgen05.st` 并不允许每个 Warp 访问全部 128 个 Lane 位置。一个 Warpgroup 内的四个 Warp 各自只能访问一个固定的 32-Lane 窗口：

| Warpgroup 内的 Warp ID | 可访问的 TMEM Lane 位置 |
| --- | --- |
| 0 | 0-31 |
| 1 | 32-63 |
| 2 | 64-95 |
| 3 | 96-127 |

所有四个 Warp 都可以访问任意 TMEM 列，唯一的区别在于它们各自的 Lane 窗口。因此，读取一个横跨全部 128 个 Lane 位置的累加器，需要四次 Warp 级访问，分别覆盖对应的窗口。这正是前几章中常说的“Warpgroup 读取 TMEM”这一简略表述的具体含义。

## `tcgen05.ld` 与 `tcgen05.st` 如何搬运数据

`tcgen05.ld` 将数据从 TMEM 加载到寄存器中，而 `tcgen05.st` 则按相反方向搬运数据。两者都是 Warp 级协同指令：Warp 内的每一个线程都执行相同的指令，并提供相同的 TMEM 地址操作数 `[taddr]`。硬件会根据每个线程的 lane ID 将数据分发到各自的寄存器中，或者将这些寄存器中的数据写回对应的 TMEM 单元。

下图以一个类似 m8n8 风格的寄存器片段（fragment）为例，展示了两个方向的数据搬运。这只是 `tcgen05.ld/st` 所支持的众多局部映射之一；实际的数据搬运方式取决于 `.shape`、`.num` 以及可选的 `.pack::16b` 或 `.unpack::16b` 修饰符。

![`tcgen05.ld` 将 TMEM 数据加载到寄存器片段中，`tcgen05.st` 则按相反方向写回](/assets/images/tcgen05_ldst.svg)

### 形状与重复因子

单条加载或存储指令搬运的数据量由 `.shape` 和 `.num` 共同决定。`.shape` 指定参与本次访问的 TMEM Lane 数量以及从每个 Lane 获取的基础数据量，而 `.num` 则对该基础数据量进行重复。例如：

```text
tcgen05.ld.sync.aligned.16x128b.x4.b32
    {r0, r1, r2, r3, r4, r5, r6, r7}, [taddr]
```

下图从左到右展开了这条指令的搬运过程。左侧的每一条水平行代表一个 TMEM Lane。每行中的四个蓝色数据组对应 `.x4` 所指定的四次重复。每个数据组包含四个单元格，代表 `.16x128b` 中的 128 位；其中每一个小单元格就是一个 32 位的 TMEM 单元。

![每个 TMEM Lane 包含四个 128 位数据组，每个线程接收八个 32 位寄存器](/assets/images/tcgen05_ldst_lane_register_volume_en.svg)

因此，左侧共包含：

```text
16 lanes × 4 groups/lane × 4 cells/group
    = 256 32-bit TMEM cells
```

右侧的 32 个方框代表该 Warp 中的 32 个线程。每个方框内部的 `r0-r7` 是该线程各自拥有的八个 32 位寄存器。`tcgen05.ld` 将这 256 个单元分发到这些寄存器中，使得每个线程获得：

```text
256 cells / 32 threads = 8 32-bit registers/thread
```

`tcgen05.st` 以相同的数据量执行反方向搬运。需要注意的是，该图仅用于统计数据总量；具体哪一个 TMEM 单元对应哪一个线程中的哪一个寄存器槽位，仍由指令的片段映射规则决定。

如果将 `.x4` 改为 `.x1`，每个 Lane 中就只剩下一个 128 位数据组。此时该指令搬运 `16 × 1 × 4 = 64` 个单元，使 32 个线程各自获得两个 32 位寄存器。

| 指令形式 | 每个 Lane 的数据量 | 每个线程的寄存器数 |
| --- | ---: | ---: |
| `.16x128b.x1` | 128 bits | 2 |
| `.16x128b.x2` | 256 bits | 4 |
| `.16x128b.x4` | 512 bits | 8 |
| `.16x128b.x8` | 1024 bits | 16 |

这里的数据搬运形状（`.shape`）不同于 MMA 的 $M \times N \times K$ 指令形状。MMA 形状给出的是矩阵乘法的逻辑维度；而此处的 `.shape` 描述的是 TMEM 与寄存器之间的硬件数据搬运形态。至于这些寄存器如何映射回逻辑矩阵元素，则由《跨代 GPU 的 Tensor Core 操作数布局》一章中介绍的寄存器片段规则加以说明。

### 16 位数据的打包与解包

每个 TMEM 单元以及 `tcgen05.ld/st` 的每个寄存器操作数都是 32 位的，但 Kernel 有时可能需要处理 16 位的数据片段。在 `tcgen05.ld` 上，`.pack::16b` 会将相邻 TMEM 列中的两个 16 位数据片段组合成一个 32 位寄存器；而在 `tcgen05.st` 上，`.unpack::16b` 会将一个 32 位寄存器拆分为两个 16 位数据片段，并写入相邻的 TMEM 列。

打包与解包仅改变数据在 TMEM 与寄存器之间传输时的组织方式，而不会改变 TMEM 的分配单位：TMEM 依然沿 Column 维度进行分配，且每个被分配的列依然包含全部 128 个 Lane 位置。

### 等待异步加载与存储完成

`tcgen05.ld` 和 `tcgen05.st` 都是异步执行的。在加载指令之后，必须先执行 `tcgen05.wait::ld`，才能使用目标寄存器中的数据。在存储指令之后，必须先执行 `tcgen05.wait::st`，才能假定写入操作已经完成。这两条等待指令分别覆盖当前线程此前发射的所有 `tcgen05.ld` 或 `tcgen05.st` 操作。

如果数据将由其他线程或 Warp 消费，仅仅等待异步操作完成本身并不足够。Kernel 还需要配合线程同步以及恰当的 `tcgen05.fence`，以在线程之间建立明确的内存顺序（ordering）。

至于从 SMEM 到 TMEM 的拷贝指令 `tcgen05.cp`，它采用了一套不同的形状集合与完成机制。它在块缩放（block-scaled）MMA 中负责搬运缩放因子的作用已在《跨代 GPU 的 Tensor Core 操作数布局》和《Blackwell Tensor Core》两章中讨论过，此处不再赘述。

在阅读一个使用 TMEM 的 Kernel 时，可以按顺序检查四件事：它分配和释放了多少列、当前 Warp 允许访问哪一段 Lane 窗口、每条 `ld/st` 指令的 `.shape` 和 `.num` 会产生多少个寄存器，以及对应的异步操作是否已经等待完成。将这四项检查串联起来，就能完整贯通 TMEM 的资源生命周期、数据布局与同步协议。
