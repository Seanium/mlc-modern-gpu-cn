<div class="callout" markdown="1">
**本章概览**

- `TileLayout` 使用 `S[...]`、`R[...]` 与偏移量（offset）来描述逻辑分块（logical tile）如何放置在具名轴（named axes）上。
- `TileLayout.apply()` 计算逻辑元素的基础物理坐标（base physical coordinate）。副本信息保留在 `layout.replica` 中，由使用该布局的 tile 操作（tile operation）负责处理。
- `ComposeLayout` 将仿射分块映射（affine tile mapping）与用于共享内存（shared memory）swizzle 的异或（XOR）地址置换结合在一起。
</div>

第 3 章（数据布局）介绍了分块形状（tile shapes）、具名轴上的步长（strides over named axes）、复制维度（replication dimensions）以及固定偏移量（fixed offsets）。本章将讲解如何在 TIRx 程序中构造、绑定并检查这些布局。

例如，以下记法描述了 TMEM 中的一个 `128x256` 分块：

```python
S[(128, 256) : (1@TLane, 1@TCol)]
```

在 TIRx 程序中，同样的记法会构造出一个可绑定到缓冲区（buffer）的 `TileLayout`：

```python
# Inside a device entry, after tcgen05.alloc has filled tmem_addr:
layout = TileLayout(S[(128, 256) : (1@TLane, 1@TCol)])
tmem = T.cuda.decl_tmem(tmem_addr[0], ty_args=[T.Tensor(
    (128, 256), "float32", scope="tmem", layout=layout,
)])
```

此时该缓冲区自身已经携带了物理布局信息。后续的 tile 操作可以直接使用这些信息，而不必重复声明哪些 lane、寄存器或线性存储位置存放着它的元素。

布局对象位于 `tvm_tirx.tirx.layout` 中；CUDA 具名轴位于 `tvm_tirx.backend.cuda.axis` 中：

```python
from tvm_tirx.tirx.layout import Axis, TileLayout, ComposeLayout, S, R
from tvm_tirx.backend.cuda.axis import laneid, warpid, tid_in_wg, TLane, TCol
from tvm_tirx.backend.cuda.layout import tmem_datapath_layout

m = Axis.get("m")
```

一个布局不必只生成单一的线性地址，其映射结果也可以包含诸如 `laneid`、`warpid`、`TLane` 与 `TCol` 之类的硬件坐标。上面的 TMEM 布局将逻辑行映射到 `TLane`，将逻辑列映射到 `TCol`。下面是一个同时使用 lane 轴与 warp 轴的寄存器分片（register fragment）示例：

```python
frag = TileLayout(
    S[(8, 2, 4, 2) : (4@laneid, 1@warpid, 1@laneid, 1)]
)
```

同一个物理轴可以多次出现。这里，第一个和第三个迭代维度（iter）都贡献到 `laneid` 轴上。最后一个步长没有显式指定轴标签，因此它使用默认轴 `m`。

第 3 章（数据布局）曾使用记法 `@reg` 来区分 lane 局部的 fragment 槽位。当前的 TIRx API 并未单独注册名为 `reg` 的轴。当布局绑定到由寄存器支撑的局部缓冲区（register-backed local buffer）时，默认轴 `m` 就表示该线程的局部线性位置。数据是否驻留在寄存器中由缓冲区的内存作用域（buffer scope）决定；在此语境下，`m` 并不意味着全局内存或共享内存。

对于 `m` 和 `TCol` 这类存储轴（storage axes），步长均以**缓冲区元素（buffer elements）**为单位计量。在 32 位 TMEM 缓冲区中，沿 `TCol` 前进一个元素即前进一个 32 位硬件 Col；而在 8 位或 16 位缓冲区中，多个相邻元素会被打包进同一个硬件 Col。本章后面的缩放因子（scale-factor）示例将具体展示这一区别。

## 交互演示

下面的交互式演示工具内置了若干常见布局预设。你可以编辑逻辑形状、`S[...]` 或 `R[...]`，选择数据类型与 swizzle 模式，并点击任意逻辑元素来检查其对应的物理坐标。

<div class="callout" markdown="1">
**原版在线交互演示**：由于原教材的 TIRx Layout 可视化器托管在 MLC 官方静态站点中，可点击直接在新窗口体验完整的预设编辑与坐标追踪功能：[打开 MLC.AI TIRx Layout 交互式演示 ↗](https://mlc.ai/modern-gpu-programming-for-mlsys/_static/tirx-layout-demo/index.html)。你也可以切换至本章的**交互精学版**，使用页面内嵌的共享内存 32-Bank XOR Swizzle 实验室进行实时验证。
</div>

该演示同样直观展示了 `TileLayout` 的基本求值过程：它首先将逻辑坐标展平（flatten），然后依据每个 iter 的范围（extent）对展平索引进行拆分（split）。每个分量根据其步长与所属轴贡献出一个基础坐标分量，随后再加上固定偏移量。演示工具还会枚举所有副本（replicas），使每个元素的全部物理拷贝都清晰可见。

## TileLayout

`TileLayout` 是 TIRx 中最核心的仿射布局对象，通常写作：

```python
TileLayout(S[shape : strides])
```

`S[...]` 是分片规约（shard spec）。它提供一系列 iter 范围与步长，将逻辑分块映射到具名轴上的基础位置。

当同一个数值必须出现在多个物理位置时，可以附加一个副本规约（replica spec）：

```python
TileLayout(S[shape : strides] + R[replica_shape : replica_stride])
```

此外还可以加上一个固定偏移量（fixed offset）：

```python
TileLayout(S[shape : strides] + R[replica_shape : replica_stride] + offset)
```

在 API 内部，每个 iter 都是一个三元组：

```text
(extent, stride, axis)
```

其中，`extent` 给出该 iter 中的位置总数，`stride` 给出每走一步移动的距离，`axis` 标识该移动所作用的物理轴。

### 分片（Shard）

分片由 `S[...]` 构造。它将逻辑索引拆分到一个或多个 iter 上，并生成基础物理坐标。前面给出的 `frag` 布局包含四个分片 iter，其范围分别为 `8`、`2`、`4` 和 `2`；它们的步长分别将这些分量映射到 `laneid`、`warpid`、再次映射到 `laneid`，以及默认线性轴 `m`。

这本质上仍是常规的“形状-步长（shape-and-stride）”映射规则，区别仅在于每个步长都归属于一个显式具名轴，而不再全都累加到单一的线性地址上。

### 副本（Replica）

副本由 `R[...]` 构造，用于描述同一逻辑元素的额外物理拷贝。副本 iter 不依赖于逻辑索引；它们在物理空间中枚举额外的偏移位置。

例如：

```python
R[2 : 4@warpid]
```

沿 `warpid` 轴放置了两份拷贝，两者之间相隔 4 个 warp。

副本表达的是“一个逻辑元素对应多个物理坐标”。它只记录这些拷贝应位于何处；至于这些拷贝具体如何生成或被消费，则由使用该布局的 tile 操作决定。

### 偏移（Offset）

偏移量会叠加到每一个映射后的坐标上。在下面的集合表达式中，我们将其记作 `O`。

例如：

```python
5@warpid
```

将整个布局沿 `warpid` 轴整体平移 5 个位置。

偏移量可用于选定分块的起始坐标，或将多个分块放置在同一硬件资源的不同区域中。

### 将三部分组合在一起

对于逻辑坐标 `x`，设 `D(x)` 为分片生成的基础坐标。`TileLayout` 会加上固定偏移量，并借助副本 iter 枚举出所有附加位置：

```text
L(x) = { D(x) + r + O | r in R }
```

其中，`r` 是由副本 iter 生成的一个偏移量。当不存在副本时，可以将 `R` 视作仅包含零偏移量的集合，因此结果集合中只有一个坐标；当存在复制时，集合中会为每一份拷贝包含一个坐标。当前的 `layout.apply()` 方法仅计算基础坐标 `D(x) + O`，并不会枚举 `R`。副本 iter 仍保留在 `layout.replica` 中，由消费该布局的 tile 操作负责处理。

完整的 TIRx 形式如下：

```python
layout = TileLayout(
    S[(8, 2, 4, 2) : (4@laneid, 1@warpid, 1@laneid, 1)]
    + R[2 : 4@warpid]
    + 5@warpid
)
```

从左向右阅读这段定义：`S[...]` 负责放置逻辑分块，`R[...]` 在相隔 4 个 warp 处添加第二份拷贝，而 `5@warpid` 将所有位置整体平移 5 个 warp。

如果分片、副本和偏移量对象已经预先直接构造完成，也可以通过以下方式创建同一个布局：

```python
TileLayout.from_iters(shard, replica, offset)
```

实际编写 Kernel 代码时通常优先使用 `S[...]` 和 `R[...]`，因为这种记法能够直观暴露出布局的形状、步长与轴信息。

## 具名轴（Named Axes）

布局中的轴并不是匿名的维度，每个名称都对应一个具体的硬件坐标或编译器定义的布局坐标。本章使用的具名轴汇总如下：

| 轴名称（Axis） | 含义（Meaning） |
|---|---|
| `bx`, `by`, `bz` | CTA 在 Grid 中的坐标 |
| `cbx`, `cby`, `cbz` | CTA 在 Cluster 中的坐标 |
| `tx` | 线程在 CTA 内的坐标 |
| `warpid`, `laneid` | Warp 编号，以及线程在其所属 Warp 内的 Lane 编号 |
| `wgid`, `tid_in_wg`, `wid_in_wg` | Warpgroup 编号，以及线程或 Warp 在 Warpgroup 内的位置 |
| `m` | 默认线性物理轴；底层存储介质由缓冲区作用域（buffer scope）决定 |
| `TLane`, `TCol` | TMEM 中的 Lane 方向与 Col 方向 |

轴名称本身是布局定义不可分割的一部分。不同轴上相同的整数值代表的是完全不同的硬件位置。例如，`1@tx` 不同于 `1@tid_in_wg`，`1@laneid` 也不同于 `1@TLane`。同时，`TCol` 的步长仍按缓冲区元素计数，仅当元素位宽为 32 位时才与硬件 Col 一一对应。

## 正向映射（Forward Mapping）

`apply()` 从逻辑坐标出发，计算由分片与偏移量共同贡献的基础物理坐标。它支持三种调用形式：

```python
layout.apply(linear_coord)
layout.apply(*shard_coord)
layout.apply(*logical_coord, shape=input_shape)
```

第三种形式最能完整展现求值过程。设逻辑坐标为：

```text
x = (x0, x1, ..., xr-1)
```

它位于如下逻辑形状内：

```text
(S0, S1, ..., Sr-1)
```

首先按行优先（row-major）顺序将逻辑坐标展平：

```text
flat = x0 * S1 * S2 * ... * Sr-1
     + x1 * S2 * ... * Sr-1
     + ...
     + xr-2 * Sr-1
     + xr-1
```

接着，按照分片的各 iter 范围（shard extents）：

```text
(e0, e1, ..., en-1)
```

对 `flat` 进行拆分，得到各分量：

```text
(c0, c1, ..., cn-1)
```

如果第 `k` 个分片 iter 的步长为 `sk`、所属轴为 `ak`，则分量 `ck` 的贡献为：

```text
ck * sk @ ak
```

同一轴上的所有贡献相加，再叠加固定偏移量，最终得到的坐标字典即为 `apply()` 的返回值。

另外两种调用形式则跳过了上述过程中的一步或两步：`layout.apply(linear_coord)` 直接接收已经展平的线性索引；`layout.apply(*shard_coord)` 为每个分片 iter 直接提供一个坐标分量，因此既不需要展平也不需要拆分。而使用 `shape=input_shape` 时，只要展平后的索引仍处于分片所表示的逻辑范围内，输入逻辑形状就可以拥有与分片范围不同的秩（rank）和分解方式。

需要再次注意：`apply()` 不会枚举副本。副本 iter 会在基础坐标之外新增物理位置，但它们始终保留在 `layout.replica` 中，交由使用该布局的 tile 操作处理。

现在来对前面由分片、副本和偏移量组合而成的 `layout` 进行求值，将 `(1, 3)` 解释为 `(8, 16)` 输入分块中的一个坐标：

```python
layout.apply(1, 3, shape=[8, 16])

# {"laneid": 5, "warpid": 5, "m": 1}
```

该结果由三步推导得出：首先，`(1, 3)` 在行优先 `(8, 16)` 形状中对应的展平索引为 `19`；随后按分片范围 `(8, 2, 4, 2)` 拆分 `19`，得到：

```text
(c0, c1, c2, c3) = (1, 0, 1, 1)
```

将各分量分别乘以对应步长并按轴累加后，得到的基础坐标为 `laneid=5`、`warpid=0` 与 `m=1`。再加上偏移量 `5@warpid`，便得到最终返回的坐标 `warpid=5`。

由于 `apply()` 不枚举副本，它仅返回这个基础位置。布局中的 `R[2 : 4@warpid]` 会告知 tile 操作需要同时处理 `warpid=5` 和 `warpid=9`。

在整个 `(8, 16)` 分块上，基础映射公式为：

```text
laneid = 4 * i + (floor(j / 2) mod 4)
warpid = floor(j / 8) + 5
m      = j mod 2
```

副本会向 `warpid` 额外加上 `0` 或 `4`。因此，分片与偏移量将该逻辑分块放置在了 warp 5 和 warp 6 上，而副本则在 warp 9 和 warp 10 上增加了一份拷贝。

## 示例：Blackwell Tensor Memory

具名轴同样可以用来描述存储坐标。TMEM 使用硬件的 Lane 与 Col 坐标，在 TIRx 布局中分别写作 `TLane` 和 `TCol`。

考虑如下布局：

```python
layout = TileLayout(
    S[(2, 128, 112) : (112@TCol, 1@TLane, 1@TCol)]
)
```

这里的逻辑分块形状与分片范围同为 `(2, 128, 112)`，因此拆分后的三个分量就是逻辑坐标本身。对于元素 `(a, l, c)`：

```text
TLane = l
TCol  = 112 * a + c
```

范围为 128、步长为 `1@TLane` 的 iter 填满了全部 128 行 TMEM Lane。另外两个 iter 共同跨越了 224 个 `TCol` 位置：

```text
TCol in [0, 224)
```

TMEM 布局的维度不必是 2 的幂。列方向的 iter 可以直接使用 112 作为范围；两个这样的区域总共占用 224 个 `TCol` 位置，无需将范围填充（pad）到 128。真实的 Kernel 往往会刻意选择这样的形状。例如，分块缩放（block-scaled）的 FP8 GEMM 可以在 TMEM 中同时为两级累加器缓冲（accumulator stages）与缩放因子分配空间，而不是让单个累加器分块占满全部 256 列。

## 缩放因子布局（Scale-Factor Layouts）

上面的累加器布局是一对一（one-to-one）的：每个逻辑累加器元素只对应一个 TMEM 坐标。而在分块缩放 MMA 中，同一组逻辑缩放因子需要同时对多个 warp 窗口可见，因此必须使用副本机制。考虑完整缩放因子布局中反复出现的 `32xsf_per_mma` 原子块（atom）：

```python
scale = TileLayout(
    S[(32, sf_per_mma) : (1@TLane, 1@TCol)]
    + R[4 : 32@TLane]
)
```

对于逻辑缩放因子坐标 `(r, s)`，分片首先生成：

```text
TLane = r
TCol  = s
```

对于 8 位（8-bit）缩放因子缓冲区，`TCol` 坐标依然是以缓冲区元素为单位计量的。四个相邻的元素位置会被打包进同一个 32 位硬件 Col 中，因此它们对应的硬件 Col 编号与字节位置（byte position）分别为 `s//4` 和 `s%4`。

接着，副本规约沿 `TLane` 方向以 32 为步长创建出 4 份拷贝：

```text
TLane = r + 32 * q, where q in {0, 1, 2, 3}
TCol  = s
```

因此，这组 32 行的数据会同时出现在 lane `0-31`、`32-63`、`64-95` 与 `96-127` 中，使每个 warp 各自的 32-lane TMEM 窗口都能访问到相同的缩放因子。完整布局还会在外层叠加对应 M 维度与 K-缩放块（K-scale-block）维度的 iter；这里的原子块只描述单次 MMA 所读取的局部模式。对应的硬件数据通路请参见第 4 章（跨代硬件布局演进）。

由此可见，累加器与缩放因子使用的是完全相同的 `TileLayout` 模型：累加器布局通常将每个元素映射到唯一的 TMEM 坐标，而缩放因子布局则在同一 `TLane`/`TCol` 空间中加入了复制（replication）。

## 常用布局构造器（Common Layout Constructors）

在编写 Kernel 时，很少需要手工拼出每一种硬件布局。TIRx 为常见模式提供了内置构造器：

```python
tmem_datapath_layout(datapath, rows, cols)
```

该函数返回由 `tcgen05.mma` 写入的 TMEM 累加器布局。参数 `datapath` 用于选择行映射模式：例如，`"D"` 对应 `M=128` 时使用的直接行映射，而 `"F"` 则对应将 `M=64` 分散映射到多个 Lane 区域的模式。

对于 warpgroup 中“每线程一行”的寄存器布局，可以直接显式写作：

```python
TileLayout(S[(128, cols) : (1@tid_in_wg, 1)])
```

将其与显式寄存器视图（explicit register views）、`Tx.apply` 以及所选定的 `tcgen05.ld` 或 `tcgen05.st` 操作码配合使用。每个 warp 负责处理其专属的 32-lane TMEM 分区，且操作数视图必须与所选指令的形状严格匹配。

## ComposeLayout

`TileLayout` 是仿射的（affine）。它能够表达具名轴上的步长、复制与偏移，因此非常适合用于寄存器分片、TMEM 分块以及缩放因子布局。

但共享内存的 swizzle **不是**仿射映射。它利用异或（XOR）对线性共享内存地址进行置换，从而改变元素落入的存储体（bank）。TIRx 将这种地址置换与仿射映射统一封装在 `ComposeLayout` 中：

```python
ComposeLayout(
    per_element=M,
    swizzle_len=B,
    atom_len=S,
    tile_layout=tile,
    swizzle_inner=True,
)
```

在这里，`tile` 必须**仅**在默认轴 `m` 上生成线性地址。求值时，先由 `tile` 布局计算出该线性地址，再由 swizzle 参数对其进行置换。`swizzle_inner=True` 选择下文所描述的常规方向；`False` 则镜像反转异或方向。若只需表示一个裸 swizzle（bare swizzle），可以将这组参数与覆盖一个 swizzle 周期的平凡恒等 `TileLayout`（trivial identity `TileLayout`）进行组合。

## 为什么需要 Swizzle

第 3 章（数据布局）已经介绍了共享内存存储体冲突（bank conflicts）与 XOR swizzling。本节将聚焦于 TIRx API 如何对其进行表示。

考虑一个行优先的 `(8, 64)` `float16` 分块：

```python
TileLayout(S[(8, 64) : (64@m, 1@m)])
```

逻辑元素 `(i, j)` 的线性元素地址为：

```text
m = 64 * i + j
```

每一行包含 64 个 `float16` 数值，即 128 字节。如果一组线程同时读取不同行中的同一列 `j`，相邻地址彼此相距 128 字节，因而会反复命中同一组 bank。

Swizzle 通过让低位地址比特依赖于高位行比特，将原本会反复撞击同一个 bank 的列访问打散到不同 bank 中。

## Swizzle 变换（The Swizzle Transform）

`ComposeLayout` 携带三个整数 swizzle 参数：

```text
per_element = M
swizzle_len = B
atom_len    = S
```

这三个参数均表示**比特数（bit counts）**，而非字节数（byte counts）。下面的公式均以线性元素地址 `m` 作为输入。

`M` 是保持不变的低位比特数，`B` 是参与异或运算的比特域宽度，`S` 是两个参与异或的比特域之间的距离。变换过程首先保留 `m` 的低 `M` 位，以确保一小段相邻元素在物理上依然连续，然后将剩余的高位右移下来：

```text
x = m >> M
```

接下来，将 `x` 的第 `[S, S+B)` 位异或到第 `[0, B)` 位上，再恢复之前保留的低 `M` 位：

```text
mask = (1 << B) - 1

low  = m & ((1 << M) - 1)
x    = m >> M
x2   = x ^ ((x >> S) & mask)

addr = (x2 << M) | low
```

合法的 swizzle 必须满足 `S >= B`。

这一变换不会改变属于该分块的逻辑元素集合，它改变的仅仅是元素在共享内存中的物理地址。后续的 MMA 读取的依然是同一个逻辑分块，但其底层 bank 访问模式已经完全不同。

## 选择 Swizzle 参数

在工程实践中，这些参数通常由数据类型和共享内存 swizzle 模式共同决定。常见模式包括 32 字节（32B）、64 字节（64B）与 128 字节（128B）swizzle。

`per_element` 保留足够多的低位元素地址比特，以使单个向量组（vector group）保持连续。对于 `float16`，一个 16 字节向量包含 8 个元素：

```text
M = log2(8) = 3
```

128 字节 swizzle 的写法如下：

```python
tile = TileLayout(S[(8, 64) : (64@m, 1@m)])
ComposeLayout(
    per_element=3,
    swizzle_len=3,
    atom_len=3,
    tile_layout=tile,
)
```

这里，128 字节是 swizzle 原子块中单行的宽度；整个原子块共包含 8 行。这组参数在保持每个 16 字节向量组内部连续的同时，通过置换更高位的地址比特，将列访问均匀分散到各个 bank 上。

实际编写 Kernel 代码时一般不应手工推导这些参数，而是依据数据类型与描述符模式（descriptor mode）直接选定配置。最关键的要求在于：**TIRx 布局、TMA 描述符以及 MMA 三者必须对共享内存的排布方式完全达成一致**。

带有 swizzle 的共享内存分配可写作：

```python
tile = TileLayout(S[(8, 64) : (64@m, 1@m)])
layout = ComposeLayout(
    per_element=3,
    swizzle_len=3,
    atom_len=3,
    tile_layout=tile,
)
```

将组合得到的 `layout` 绑定到共享内存缓冲区后，我们就可以借此检查具体的地址映射结果。

## 示例：对 `(8, 64)` `float16` 分块应用 128B Swizzle

继续沿用上面的 128 字节 swizzle。行优先分块的初始线性元素地址为：

```text
m = 64 * i + j
```

定义：

```text
q = floor(j / 8)
r = j mod 8
```

代入 swizzle 变换公式可得：

```text
addr = 64 * i + 8 * (q xor i) + r
```

对于第 `j=0` 列，`q` 和 `r` 均为 0，因此：

```text
addr = 72 * i
```

共享内存拥有 32 个 bank，每个 bank 的宽度为 4 字节（bank word）。对于 `float16`（每个元素 2 字节）：

```text
bank = floor(addr / 2) mod 32
```

于是，这 8 行分别映射到：

```text
i = 0: bank 0
i = 1: bank 4
i = 2: bank 8
i = 3: bank 12
i = 4: bank 16
i = 5: bank 20
i = 6: bank 24
i = 7: bank 28
```

该列访问落在了 8 个彼此不同的 bank 上。而在不做 swizzle 时，同一列的地址为 `m=64*i`，于是：

```text
bank = floor(64 * i / 2) mod 32 = 0
```

全部 8 行都会撞击到 bank 0 上。Swizzle 保持逻辑分块不变，仅通过重排物理地址就使这一访问模式不再集中于单一 bank。

需要注意，上述推导仅证明了此处 `float16` 的列访问被分散到了 8 个 bank 上。其他访问模式是否无冲突（conflict-free），仍取决于具体的数据类型、访存位宽以及硬件指令的访问形状。你可以修改本章开头演示工具中的数据类型与 swizzle 模式，直接对比它们的地址映射效果。

总结而言：对于已有内置构造器覆盖的 `tcgen05` 布局，请直接使用 `tmem_datapath_layout`；其他仿射布局则使用 `S[...]`、`R[...]` 与偏移量组合表达。在检查 `TileLayout` 时务必牢记，`apply()` 仅计算基础物理坐标，不会枚举副本。而共享内存 swizzle 则通过将 `ComposeLayout(per_element, swizzle_len, atom_len, tile_layout)` 叠加在仅产生线性 `m` 地址的分块布局上来实现。
