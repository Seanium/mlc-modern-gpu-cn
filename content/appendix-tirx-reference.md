本章从 TIRx 快速入门的演练中独立抽离，提供编写 TIRx 设备核函数（device kernel）所需的完整语言特性集合，涵盖解析器工具、数据类型与表达式、缓冲区与内存、控制流以及线程同步。当你需要查询某一特性的精确拼写或语义时，可直接查阅本参考手册。

## 数据类型与表达式

每一个 TIRx 表达式都携带一个高层的**类型（type）**。标量类型和向量类型同时还包含一个底层的**数据类型（dtype）**。

### 表达式数据类型（Expression dtypes）

标量或向量 `Expr` 通过 `.ty` 暴露其 `PrimType`，并通过 `.ty.dtype` 暴露其元素数据类型——包括 `float32`、`float16`、`bfloat16`、`int32`、`uint8`、`bool`、低精度类型 `float8_e4m3fn` / `float4_e2m1fn` 等，以及向量形式（例如 `float32x4`）。（指针表达式则具有 `PtrType`。）每种数据类型都会打印为与之对应的 CUDA 类型。下面的示例展示了跨多种数据类型分配局部（local）与共享（shared）缓冲区，以及执行向量化的 `float32x4` 加载/存储：

```python
@T.function
def dtypes(A: T.Tensor((256,), "float32"), O: T.Tensor((256,), "float32")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=[1], block=[64])); bx = T.cuda.block_idx("x"); tx = T.cuda.thread_idx("x")
    f16  = T.alloc_local((1,), "float16")        # register scalars ...
    bf16 = T.alloc_local((1,), "bfloat16")
    i32  = T.alloc_local((1,), "int32")
    u8   = T.alloc_local((1,), "uint8")
    b1   = T.alloc_local((1,), "bool")
    sm   = T.alloc_shared((64,), "float16")      # ... and a shared tile
    v    = T.alloc_local((1,), "float32x4")      # a vector-dtype register (float4)
    A4 = T.decl_tensor(A.data, ty_args=[T.Tensor((64,), "float32x4")])
    O4 = T.decl_tensor(O.data, ty_args=[T.Tensor((64,), "float32x4")])
    v[0] = A4[tx]                               # vectorized load
    O4[tx] = v[0]                               # vectorized store
    # ... (use f16/bf16/i32/u8/b1/sm) ...
```

上述代码降级（lower）为如下生成的 CUDA 代码（略去样板部分）：

```c++
half          f16_ptr[1];               // float16
nv_bfloat16   bf16_ptr[1];              // bfloat16
int           i32_ptr[1];               // int32
uchar         u8_ptr[1];                // uint8
bool          b1_ptr[1];                // bool
__shared__ alignas(64) half sm_ptr[64]; // shared float16
float4        v_ptr[1];                 // float32x4  (vector)
v_ptr[0]                  = *(float4*)(A_ptr + tx * 4);   // vectorized load
*(float4*)(O_ptr + tx * 4) = v_ptr[0];                   // vectorized store
```

缓冲区自身的 dtype 可以直接是**向量类型**：`T.alloc_local((1,), "float32x4")` 会直接声明一个 `float4` 寄存器（以 `v[0]` 索引），而 `float32x4` 张量视图则以单次 16 字节访存完成搬运。向量 dtype 同样可用于普通张量和标量。

由此得到的 dtype → CUDA 类型映射如下：

| dtype → CUDA | dtype → CUDA | dtype → CUDA |
| :--- | :--- | :--- |
| `float32` → `float` | `float16` → `half` | `bfloat16` → `nv_bfloat16` |
| `int32` → `int` | `uint8` → `uchar` | `bool` → `bool` |
| `float32x4` → `float4` | `PtrType` → `T*` | （向量 dtype → CUDA 向量类型） |

### `dtype` 与 `type` 的区别

`dtype` 是*底层*概念——它说明“比特表示是什么”。而表达式的 `.ty` 是其高层的**类型（type）**：对于标量或向量是 `PrimType(dtype)`，对于指针则是 `PtrType(PrimType(dtype), scope)`。大多数表达式具有 `PrimType`；两者的区分主要在**指针**场景下至关重要。

### 指针（`handle`）

缓冲区值是一个类型为 `TensorType` 的 `Var`。它的 `data` 属性投射出一个**不可变**的、指针类型的 `Expr`；该投射本身不必是一个 `Var`。这一设计决定了获取和复用指针的方式：

- `T.alloc_tensor(ty_args=[T.Tensor(...)])` 分配存储空间，**同时**定义其 `data` 指针。
- `T.decl_tensor(ptr, ty_args=[T.Tensor(...)])` 在已有兼容指针表达式 `ptr` 之上声明一个缓冲区。
- 若要用一个指针**表达式**来支撑缓冲区——例如用 `T.ptx.mapa.u64`（PTX `mapa` 指令）获取集群（cluster）中另一个 CTA 的共享内存地址——需要先将 `mapa.u64` 返回的原始 `uint64` 地址转换为带有目标元素类型和存储作用域的指针。转换后的带类型指针表达式可直接传给 `T.decl_tensor`；若先将其赋给一个未加类型注解的名称，则会创建一个不可变的 `Bind`：

```python
from tvm_tirx.ir import PtrType

mapped = T.alloc_local((1,), "uint64")
T.ptx.mapa.u64(mapped[0], mbar.ptr_to([0]), T.uint32(0))
ptr = T.reinterpret(mapped[0], ty=PtrType("uint64", "shared"))
remote_mbar = T.decl_tensor(ptr, ty_args=[T.Tensor(
    (1,), "uint64", scope="shared", layout="default")])
```

指针绑定不能重新赋值；若需表示不同的指针值，请使用新的名称。

---

## 缓冲区与内存

核函数参数使用 `T.Tensor` 注解；函数体内的暂存（scratch）缓冲区则通过下面两种声明 API 之一创建。使用 `A[i, j]` 索引缓冲区，使用 `A[m0:m0+BM, 0:BK]` 对其切片（得到一个 `TensorRegion`），并通过 `A.ptr_to([i, j])` 获取元素指针或通过 `A.data` 获取原始数据指针。

### 声明缓冲区

创建张量有两个基础 API：

- `T.alloc_tensor(ty_args=[T.Tensor(shape, dtype, scope=..., layout=...)])` **分配新的存储空间**并返回一个类型为 `TensorType` 的张量值。`T.alloc_shared` / `T.alloc_local` 是其分配简写形式。
- `T.decl_tensor(data, ty_args=[T.Tensor(...)])` 在已有带类型指针之上**声明一个视图**而不分配存储空间。对于张量内存（tensor memory），请配合列地址使用 `T.cuda.decl_tmem`，详见下文。

缓冲区的 `data` 属性是一个不可变的带类型指针 `Expr`，它不必是 `Var`。`T.decl_tensor` 可以直接接受兼容的指针表达式——参见上文“数据类型与表达式”一节。

两种声明方式共享同一套描述符，最核心的参数如下：

| 参数 | 含义 |
| :--- | :--- |
| `dtype` | 元素类型——`"float32"`、`"float16"`、`"float4_e2m1fn"` 等 |
| `shape` | 逻辑形状（各维度长度组成的元组） |
| `layout` | 物理映射（`TileLayout`）；`"default"` 表示稠密行主序（dense row-major） |
| 指针 / TMEM 列地址 | 调用 `T.decl_tensor` 前可用 `T.ptr_byte_offset` 对指针做字节偏移；对 `T.cuda.decl_tmem` 则传入 TMEM 列地址 |
| `align` | 数据指针的对齐字节数 |

`scope` 参数用于选择内存空间：

| 作用域（Scope） | 简写（Shorthand） | 对应内存 |
| :--- | :--- | :--- |
| `"global"` | （默认） | 设备全局内存（device global memory） |
| `"shared"` | `T.alloc_shared` | 静态共享内存（`__shared__`） |
| `"shared.dyn"` | （内存池） | 动态共享内存（池化管理——见下文） |
| `"local"` | `T.alloc_local` | 每线程私有寄存器（per-thread registers） |
| `"tmem"` | （TMEM 池） | Blackwell 张量内存（tensor memory，见下文） |

```python
A = T.decl_tensor(A_ptr, ty_args=[T.Tensor((M, K), "float16", scope="global", align=16)])   # parameter buffer
As = T.alloc_shared((BM, BK), "float16")                 # new shared tile
acc = T.alloc_local((4,), "float32")                     # register accumulator
view = T.decl_tensor(As.data, ty_args=[T.Tensor((BM, BK), "float16", scope="shared", layout="default")])  # a view over As
```

**基于指针的缓冲区本质上只是附着在指针上的元数据。** 对于任意非 `tmem` 缓冲区，声明即“指针 + 布局”，而索引操作会解析为如下地址计算：

```text
addr(buffer[coord]) = buffer.data + elem_offset + layout.apply(*coord, shape=shape)["m"]
```

（`layout.apply` 返回按轴划分的映射，其 `"m"` 分量即为元素偏移量。）因此，*完全相同*的逻辑访问会仅仅因为缓冲区元数据的不同，编译出截然不同的地址算术。例如，在 $4 \times 8$ 区域上执行 `B[i, j] = A[i, j] + 1`，以四种不同方式声明 `B`：

```python
from tvm_tirx.tirx.layout import TileLayout, S
from tvm_tirx.backend.cuda.axis import laneid

B = T.decl_tensor(p, ty_args=[T.Tensor((4, 8), "float32", scope="global")])                                       # row-major
B = T.decl_tensor(p, ty_args=[T.Tensor((4, 8), "float32", scope="global", layout=TileLayout(S[(4, 8):(1, 4)]))])  # column-major
B = T.decl_tensor(T.ptr_byte_offset(p, (64) * 4, ty=T.Ptr("float32", "global")), ty_args=[T.Tensor((4, 8), "float32", scope="global")])                       # shifted view
B = T.decl_tensor(p, ty_args=[T.Tensor((4, 8), "float32", scope="global", layout=TileLayout(S[(4, 8):(16, 1)]))]) # row stride 16
```

每一种声明都会让 `B[i, j]` 在生成的 CUDA 代码中降级为不同的下标（`A[i, j]` 的加载始终保持 `i*8 + j`——变化的只有 `B` 的元数据）：

```c++
B_ptr[((i * 8) + j)]        = ...;   // row-major:        i*8 + j
B_ptr[((j * 4) + i)]        = ...;   // column-major:     j*4 + i
B_ptr[(((i * 8) + j) + 64)] = ...;   // elem_offset=64:   i*8 + j + 64
B_ptr[((i * 16) + j)]       = ...;   // row stride 16:    i*16 + j
```

### 共享内存（Shared memory）

共享内存分为两种形式——**静态（static）**（编译期固定大小）与**动态（dynamic）**（启动期确定大小）——外加一个用于管理动态共享内存的内存池辅助类。

#### 静态共享内存（Static）

最简单的共享缓冲区是**静态**共享内存——即 `T.alloc_shared`（对应 `scope="shared"`），其大小在编译期固定。将数据暂存其中，通过 `cta_sync` 确保整个线程块都能看到写入结果，然后再将其读回：

```python
@T.function
def smem_demo(A: T.Tensor((128,), "float32"), B: T.Tensor((128,), "float32")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=[1], block=[128]))
    bx = T.cuda.block_idx("x")
    tx = T.cuda.thread_idx("x")
    sm = T.alloc_shared((128,), "float32")   # static shared memory
    sm[tx] = A[tx]
    T.cuda.cta_sync()
    B[tx] = sm[tx] * T.float32(2.0)
```

它会降级为一个普通的 `__shared__` 数组（生成的 CUDA 代码，略去样板部分）：

```c++
extern "C" __global__ void __launch_bounds__(128)
smem_demo_kernel(float* __restrict__ A_ptr, float* __restrict__ B_ptr) {
  int tx = ((int)threadIdx.x);
  __shared__ alignas(64) float sm_ptr[128];      // T.alloc_shared
  sm_ptr[tx] = A_ptr[tx];
  __syncthreads();                               // T.cuda.cta_sync()
  B_ptr[tx] = sm_ptr[tx] * 2.0f;
}
```

#### 动态共享内存（Dynamic）

**动态**共享内存（`scope="shared.dyn"`）按每次核函数启动确定大小（对应启动参数 `sharedMemBytes`），而非在编译期固定。一个核函数中**只能有一次**动态共享内存分配——即一块统一的*内存区（arena）*。因此你只需分配一次，再将各个张量声明（`decl`）为指向该区域的视图：调用 `T.decl_tensor` 传入 arena 指针，并用 `T.ptr_byte_offset` 选择字节偏移：

```python
arena = T.alloc_tensor(ty_args=[T.Tensor((128,), "float32", scope="shared.dyn")])   # the one arena
As = T.decl_tensor(arena.data, ty_args=[T.Tensor((64,), "float32", scope="shared.dyn")])                 # offset 0
Bs = T.decl_tensor(T.ptr_byte_offset(arena.data, (64) * 4, ty=T.Ptr("float32", "shared.dyn")), ty_args=[T.Tensor((64,), "float32", scope="shared.dyn")]) # offset 64
As[tx] = A[tx]
Bs[tx] = B[tx]
T.cuda.cta_sync()
C[tx] = As[tx] + Bs[tx]
```

两个视图共享同一个 `extern __shared__` arena（生成的 CUDA 代码，略去样板部分；为清晰起见将 arena 命名为 `smem`）：

```c++
extern __shared__ __align__(64) float smem[];   // the one dynamic-shared arena
smem[tx]      = A_ptr[tx];                       // As — view at offset 0
smem[tx + 64] = B_ptr[tx];                       // Bs — view at offset 64
__syncthreads();
C_ptr[tx] = smem[tx] + smem[tx + 64];
```

（在 `shared.dyn` 作用域中调用两次独立的 `alloc_tensor` 会报错——*每个核函数只允许存在一次动态共享内存分配*。）综上，静态共享内存在编译期确定大小（`__shared__ T x[N];`）；动态共享内存则是这唯一一块启动期定大小的 arena，配合在其内部不同偏移处 `decl` 出的视图来使用。

<div class="callout" markdown="1">
**TVM 如何标注动态共享内存大小。** 上例中 arena 的大小在编译期已知（此处为 `128` 个 float = `512` 字节）。在降级阶段，TVM 会向设备核函数的 `tirx.kernel_launch_params` 追加 `"tirx.use_dyn_shared_memory"` 标记，而主机端启动器（host launcher）会计算总字节数并将其作为最后一个启动参数传入：

```text
# device kernel attribute:
"tirx.kernel_launch_params": ["blockIdx.x", "threadIdx.x", "tirx.use_dyn_shared_memory"]

# host-side launch call  (..., gridDim.x, blockDim.x, dyn_shared_bytes):
T.call_packed("dyn_kernel", A.data, B.data, C.data, 1, 64, 512)
```

在运行时，该 `512` 会成为 `cuLaunchKernelEx` 调用中的 `config.sharedMemBytes`。你无需手动设置它——编译器会自动从 `shared.dyn` 分配的大小推导得出。
</div>

#### 内存池语法糖（Pool sugar）

`SMEMPool` 自动接管了上述 arena 的偏移记账——它通过指针递增分配（bump allocation）计算偏移量，免去手动 `decl` 视图的繁琐。除了 `alloc` / `commit` 之外，它还支持按缓冲区指定 `align=`、用于自动构造 MMA 兼容 Swizzle 布局的 `alloc_tcgen05_mma_AB` 辅助方法，以及用于回退游标以复用空间的 `move_base_to`：

```python
from tvm_tirx.backend.cuda.lang import SMEMPool

pool = SMEMPool()                          # bump allocator over shared.dyn
As = pool.alloc((BM, BK), "float16", align=128)   # carve a tile
Bs = pool.alloc((BK, BN), "float16", align=128)
Cs = pool.alloc_tcgen05_mma_AB((BM, BN), "float16")  # MMA-compatible, swizzle inferred
pool.commit()                                 # finalize the pool's size
# pool.move_base_to(offset) rewinds the cursor to reuse space
```

该内存池同样可以预留用于存放 TMEM 分配地址的共享内存槽位。

### 寄存器（Registers）

每线程私有暂存空间使用 `local` 作用域。通过 `T.alloc_local(shape, dtype)`（即 `scope="local"`）进行分配：它为每个线程私有。静态索引的局部数组通常会被标量化（scalarize）进寄存器，而动态索引的数组或在寄存器压力过高时的变量则可能溢出使用局部内存（local memory）。

```python
r = T.alloc_local((4,), "float32")   # per-thread register array
for k in T.unroll(4):
    r[k] = A[tx, k]
# ... compute on r[0..3] ...
```

```c++
alignas(64) float r_ptr[4];          // per-thread, register-resident
r_ptr[0] = A_ptr[tx * 4 + 0];
r_ptr[1] = A_ptr[tx * 4 + 1];
// ...
```

<div class="callout" markdown="1">
这里的 `alignas(64)` 是缓冲区的*默认*对齐——缓冲区的 `data_alignment` 默认值为 `runtime::kAllocAlignment`（64 字节），CUDA 代码生成器会将其印在每一次分配上，包括每线程的 `local` 数组（尽管在寄存器上它没有意义）。对于这些驻留在寄存器中的数组，这**不会产生任何性能影响**：所有下标在编译期均可静态解析的线程局部数组会被 `nvcc`/`ptxas` 提升到寄存器（聚合体标量替换，Scalar Replacement of Aggregates，简称 SROA），因此它根本不会落入可寻址的局部内存中，对齐属性也就成了空操作。（只有当一个动态索引的数组真正溢出到局部内存时，才会实际受到该过度对齐的影响，但这属于非常规情况。）针对 `local` 作用域寄存器数组的过度对齐是一个已知的待打磨细节，后续计划改为使用该 dtype 的自然对齐。
</div>

#### 标量（Scalar）

标量本质上就是一个**单元素**寄存器数组——严格来说，它并不需要成为一个独立概念。你完全可以分配一个长度为 1 的 `local` 缓冲区并通过 `[0]` 来索引：

```python
phase = T.alloc_local((1,), "int32")   # 1-element register array
phase[0] = 0
while phase[0] < 4:
    acc = acc + A[tx, phase[0]]
    phase[0] += 1
```

但到处写 `phase[0]` 非常笨拙，因此**标量**正是为此提供的语法糖——一个你可以直接**按名称**读写的单元素寄存器缓冲区：

```python
phase: T.int32 = 0                 # mutable scalar (sugar for the above)
while phase < 4:
    acc = acc + A[tx, phase]
    phase += 1

s = T.local_scalar("int32")        # explicit form; assign by name (s = ..., not s[0])
acc: T.float32 = 0.0               # a type-annotated assignment also makes one
```

这两种写法不只是“相似”——它们解析出来的 TIRx **在结构上完全相同**。该语法糖完全在解析器中消解：`phase: T.int32` *就是*那个单元素 `local` 缓冲区，而 `phase` / `phase += 1` *就是* `phase[0]` / `phase[0] += 1`。对这两种写法生成的核函数调用 `tvm_tirx.ir.assert_structural_equal` 会直接通过。标量访问的是同一个单元素局部张量，只是允许你省略 `[0]`。（`T.local_scalar` / `T.shared_scalar` / `T.alloc_scalar` 可显式指定作用域。）

<div class="callout" markdown="1">
**为什么不直接使用标量类型的 `Var`？** 在带类型的 TIRx 中，两种形式都有各自的 `Var` 身份。缓冲区值是一个具有 `TensorType` 的 `Var`；存储操作（store）会修改缓冲区的内容，而不会重新绑定该 `Var`。相反，下文介绍的 `T.let` 创建的是一个具有单次不可变绑定的标量类型 `Var`。因此，可变标量必须由一个可被反复存储写入的单元素缓冲区来支撑。
</div>

#### `let` 绑定

`T.let` 绑定是**不可变**的——它对应单个 `Bind` 节点（一个命名值，而非缓冲区）。适合用于派生常量：

```python
n: T.let = M * K               # immutable binding (Bind)
half: T.let[T.int32] = N // 2  # ... with an explicit type
```

它会降级为一个**普通的标量 C 变量**——而不是缓冲区（没有数组，也没有 `[0]`）。例如对于 `half: T.let = m * 2`（其中 `m` 为运行时值）：

```c++
int half = m * 2;     // the `let` -> a const-like local
```

由于该值不可变，化简器（simplifier）可以自由地对其进行常量传播与公共子表达式消除（CSE），因此在使用点处你经常会看到直接替换成了 `m * 2`（或通过公共子表达式临时变量共享），而非对 `half` 的引用。

<div class="callout" markdown="1">
**为什么要专门设置不可变绑定？** 因为该值不会改变，算术分析器（arithmetic analyzer）会在化简 `Bind` 时在内部调用 `arith::Analyzer::Bind` 将变量绑定到该表达式，从而使得关于该值的所有已证明性质——常量边界、模集合（modular set，即整除性与对齐性质）、取值范围——能够**传播到每一个使用点**。这些信息将直接服务于下标化简、越界检查消除以及对齐/向量化决策。相比之下，*可变*标量是一次内存加载（`buf[0]`）：分析器无法假设它保持不变，因而上述任何性质都无法向下传播。此外，`let` 是一个纯值——没有内存分配，可自由内联/替换/CSE——而标量则是一个带有 load/store 语义的单元素缓冲区。
</div>

### 张量内存（Tensor memory）

Blackwell 的*张量内存（tensor memory，TMEM）*并非普通的暂存作用域：它必须通过 Warp 统一执行的 `tcgen05.alloc` / `tcgen05.dealloc` 指令显式预留与释放。每个张量视图使用 `T.cuda.decl_tmem(column, ty_args=[T.Tensor(..., scope="tmem", layout=...)])` 声明。列地址（column address）是必填项；仅靠 `T.alloc_tensor` 并不会预留 TMEM，也无法工作。与共享内存不同，张量内存不能直接按地址寻址：只能通过 `tcgen05` 家族的 `mma` / `ld` / `st` / `cp` 指令进行读写。

若手动管理，由单个 Warp 发起分配并将列地址写入共享内存槽位，随后在各个列偏移处 `decl` 出张量视图，最后在结束时由单个 Warp 释放：

```python
addr = T.alloc_shared((1,), "uint32")
if warp_id == alloc_warp:
    T.ptx[f"tcgen05.alloc.cta_group::{cta_group}.sync.aligned.shared::cta.b32"](
        addr.ptr_to([0]), 512)
T.cuda.cta_sync()
acc = T.cuda.decl_tmem(addr[0], ty_args=[T.Tensor(
    (CTA_M, 512), "float32", scope="tmem", layout=tmem_layout)])
# ... issue and wait for all MMA / TMEM transfers ...
T.cuda.cta_sync()
if warp_id == alloc_warp:
    T.ptx[f"tcgen05.relinquish_alloc_permit.cta_group::{cta_group}.sync.aligned"]()
    T.ptx[f"tcgen05.dealloc.cta_group::{cta_group}.sync.aligned.b32"](addr[0], 512)
```

列偏移量和 `tmem_layout`（一种 Datapath D/F 布局）由你自己管理；下面的视图操作共享同一块 TMEM 分配。

#### 视图（Views）

无需重新分配即可将已有的 TMEM 分配切分为多个视图：

```python
acc0 = acc.sub[:, :128]
acc1 = acc.sub[:, 128:256]
```

完整示例可参见第三部分的 GEMM 核函数章节。

### 缓冲区 API（Buffer APIs）

张量值携带着指针以及 `TensorType` 访问契约，因此它的大多数方法都是*编译期*的形状变换或类型重解释——只改变索引算术或返回指针，本身不会发射任何运行时指令。常用方法如下：

| 方法 | 作用 |
| :--- | :--- |
| `B.data` | 带类型的基址指针表达式；打印为 `B_ptr` |
| `B.ptr_to([i, j])` | 指向单个元素的带类型指针（`address_of`）；打印为 `&B_ptr[…]` |
| 向量类型的 `T.decl_tensor` 视图 | 向量化加载/存储；打印为 `*(float4*)(B_ptr + …)` |
| `B.view(*shape, layout=…)` | 在新形状/布局下重解释同一块存储（零拷贝） |
| `T.decl_tensor(B.data, ty_args=[T.Tensor(...)])` | 获取调用线程对 `local` 缓冲区的私有寄存器切片 |
| `B.permute(*dims)` | 轴重排视图（转置后的布局） |

**指针——`ptr_to` / `data`。** `ptr_to` 用于将元素地址传递给内联原语或内联函数；`data` 则是基址指针：

```python
B[tx] = T.cuda.func_call("ld", A.ptr_to([tx]), SRC, ty="float32")
```

```c++
B_ptr[tx] = ld(&A_ptr[tx]);          // ptr_to([tx]) -> &A_ptr[tx];  A.data -> A_ptr
```

**向量化访问——带类型向量视图。** 将多个元素打包为一次宽位宽搬运（另见上文“数据类型与表达式”）：

```python
A4 = T.decl_tensor(A.data, ty_args=[T.Tensor((N // 4,), "float32x4")])
B4 = T.decl_tensor(B.data, ty_args=[T.Tensor((N // 4,), "float32x4")])
B4[tx] = A4[tx]
```

```c++
*(float4*)(B_ptr + tx * 4) = *(float4*)(A_ptr + tx * 4);
```

**变形 / 重解释——`view` / `permute`。** 两者均为纯元数据操作；数据指针保持不变，仅索引算术发生变化。`A.view(64, 4)` 将 256 个元素的缓冲区视为 `64×4`；`A2.permute(1, 0)` 则转置这两个轴：

```python
A2 = A.view(64, 4);     y = A2[tx, 0] + A2[tx, 3]   # A2[tx, j] -> A_ptr[tx*4 + j]
At = A2.permute(1, 0);  z = At[i, j]                # At[i, j]  -> A_ptr[j*4 + i]
```

```c++
A2_ptr[tx * 4]  /* +3 */                 // view: row-major 64x4 index
At_ptr[(j * 4) + i]                       // permute: swapped strides
```

**寄存器——显式局部视图。** 线程轴布局会将逻辑元素分布到各个线程上。可以先声明当前线程所拥有的 8 个物理寄存器的稠密视图，再对该视图做变形：

```python
R  = T.alloc_tensor(ty_args=[T.Tensor((32, 8), "float32", scope="local", layout=TileLayout(S[(32, 8) : (1 @ laneid, 1)]))])
R_flat = T.decl_tensor(R.data, ty_args=[T.Tensor((8,), "float32", scope="local", layout="default")])
R_2d = R_flat.view(2, 4)
```

```c++
alignas(64) float R_flat_ptr[8];         // the lane's private registers
```

---

## 控制流

TIRx 提供了 `if`、多种循环形式以及 `while`。它们各自直接映射到对应的 CUDA 控制流。

### `if` 条件分支

Python 中的 `if` / `else` 会变为 CUDA 中的 `if` / `else`。你可以用线程/Lane 比较来守卫计算工作，或使用 `T.cuda.elect_sync()` 选举单个发射线程：

```python
if tx < 128:
    A[tx] = A[tx] * T.float32(2.0)
else:
    A[tx] = A[tx] + T.float32(1.0)

if T.cuda.elect_sync():
    pass                             # one elected lane (e.g. to issue TMA/MMA)
```

```c++
if (((int)threadIdx.x) < 128) {
  A_ptr[tx] = A_ptr[tx] * 2.0f;
} else {
  A_ptr[tx] = A_ptr[tx] + 1.0f;
}
```

如果需要在表达式层级做二选一而不引入显式的 TIRx 控制流分支，可使用 `T.if_then_else(cond, a, b)`。它会降级为三元条件表达式；最终选用何种机器指令来实现该表达式仍由后端决定：

```c++
O_ptr[tx] = (A_ptr[tx] > 0.0f) ? A_ptr[tx] : 0.0f;
```

### 一致控制流与发散控制流（Uniform vs. divergent control flow）

对于普通计算任务，像 `if tx < 128` 这样的每线程守卫完全没有问题；但**集合（collective）**操作必须由它所同步的每一个线程*一致地（uniformly）*到达。

例如，`T.cuda.cta_sync()` 映射到 `__syncthreads()`，它要求线程块内的所有线程共同参与。它绝不能放在线程发散或 Warpgroup 发散的分支中：如果将其置于 `if wg_id == 0:` 内部，其他 Warpgroup 永远不会到达该同步点，导致核函数死锁。当仅需同步单个 Warpgroup 时，请使用 Warpgroup 作用域的 `T.cuda.warpgroup_sync(id)`（详见 GEMM 进阶章节与下文“CUDA C++/PTX 内联原语”一节）。

同样的谨慎也适用于屏障初始化。高层封装 `MBarrier.init()` 会自动发出单线程守卫（`if (threadIdx.x < 1)`）。若将该调用嵌套在另一个发散分支内部，可能导致屏障未被初始化，进而触发未指明的启动失败（unspecified launch failure）。而原始的 `T.ptx.mbarrier.init.shared__cta.b64` 内联原语不会自动添加此守卫，调用方必须自行选定执行初始化的线程。

### 循环（`loop`）

循环共有四种形式；普通的 Python `range` 会转为 `T.serial`：

- `T.serial(n)` —— 顺序循环（`ptxas` 仍可能对其进行展开）。
- `T.unroll(n)` —— 完全展开（展开为直线型顺序语句）。
- `T.vectorized(n)` —— 向量化循环。
- `T.grid(*extents)` —— 多重嵌套循环。

循环内部支持 `break` / `continue`。

```python
for i, j in T.grid(8, 8):
    B[i, j] = T.max(A[i, j], T.float32(0.0))
```

```c++
for (int i = 0; i < 8; ++i)
  for (int j = 0; j < 8; ++j)
    B_ptr[i * 8 + j] = max(A_ptr[i * 8 + j], 0.0f);
```

而 `T.unroll(4)` 则会直接展开为四条直线型语句，不再保留循环结构。

### `while` 循环

`while` 循环持续执行直到条件为假。请配合可变标量计数器使用（参见上文“缓冲区与内存”一节）：

```python
i: T.int32 = 0
while i < 64:
    A[i] = A[i] + T.float32(1.0)
    i += 1
```

它会降级为一个带提前退出 `break` 的 `while (1)`（计数器是一个单元素寄存器缓冲区）：

```c++
int i_ptr[1];
i_ptr[0] = 0;
while (1) {
  if (!(i_ptr[0] < 64)) { break; }
  A_ptr[i_ptr[0]] = A_ptr[i_ptr[0]] + 1.0f;
  i_ptr[0] = i_ptr[0] + 1;
}
```

---

## CUDA C++/PTX 内联原语

当没有现成的 Tile 原语覆盖所需操作时，有两种更底层的方案可用：**调用后端内联原语**（来自 `tvm_tirx.backend.cuda` 的 `T.cuda.*` / `T.ptx.*` 命名空间），或者**内联原始 CUDA** 源码。

### 调用后端内联原语

`T.cuda.*` 与 `T.ptx.*` 直接暴露 CUDA 后端的设备内联原语——包括线程同步、mbarrier、归约，以及 PTX 数据搬运 / MMA 指令族：

```python
T.cuda.cta_sync()                    # block barrier (__syncthreads)
T.cuda.warp_sync()                   # __syncwarp
T.cuda.warpgroup_sync(8)             # warpgroup barrier

bar = T.alloc_shared((1,), "uint64")
T.ptx.mbarrier.init.shared__cta.b64(bar.data, 1)     # mbarrier for async completion
T.cuda.mbarrier_wait(bar.data, phase)
```

下面是一个完整可运行的示例——借助 `T.gpu_warp_shuffle_xor` 实现 Warp 级全归约（all-reduce）：

```python
@T.function
def warp_reduce(A: T.Tensor((32,), "float32", align=16)):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=[1], block=32))
    cta_id = T.cuda.block_idx("x"); warp_id = T.cuda.warp_id(); lane_id = T.cuda.lane_id()
    v = T.alloc_local((1,), "float32"); i = T.alloc_local((1,), "int32")
    v[0] = T.float32(31 - lane_id)
    i[0] = 16
    while i[0] >= 1:
        v[0] += T.gpu_warp_shuffle_xor(0xFFFFFFFF, v[0], i[0], 32, 32)
        i[0] = i[0] // 2
    A[lane_id] = v[0]
```

其中的 shuffle 操作直接降级为 `__shfl_xor_sync`：

```c++
v_ptr[0] = v_ptr[0] + __shfl_xor_sync(0xFFFFFFFF, v_ptr[0], i_ptr[0], 32);
```

`T.ptx.*` / `T.cuda.*` 下的其他指令族还包括：`cp.async`（LDGSTS）、`cp.async.bulk.tensor`（TMA）、`ldmatrix` / `stmatrix`、`tcgen05.*`（Blackwell MMA）、`atomic_add`、`fence` 等。完整的 `tvm_tirx.backend.cuda` 接口请查阅后端 API 参考。

### 同步语义

在 GEMM 和 Flash Attention 核函数中，有四种同步机制反复出现。由于它们控制着异步硬件引擎和并行线程组，误用其中任意一种通常都会导致静默数据损坏或死锁。

**Mbarrier 相位（Mbarrier Phases）。** Mbarrier 使用单个内部相位比特（phase bit）来跟踪到达状态。`T.cuda.mbarrier_wait(bar, phase)` 原语会持续阻塞，直到屏障的内部相位与调用方传入的 `phase` 参数*不同*为止。因此，在跨循环迭代复用同一个屏障时，调用方必须在每次等待完成后翻转其本地相位跟踪器（`phase ^= 1`）。如果忘记翻转，后续的等待可能会因为匹配到更早阶段的相位而提前返回，从而让消费者在当前生产者或异步操作尚未完成时就读取数据。GEMM 基础章节给出了完整的相位跟踪表。

**线程选举（Election）。** `T.cuda.elect_sync()` 会在*一个 Warp 内选举单个活跃 Lane*——既不一定是 Lane 0，也不是整个 CTA 只选一个线程。要将发射者精确收窄到唯一的一个线程，必须配合 Warp 级守卫使用。在 GEMM 基础章节中，正是通过 `if warp_id == 0:` 紧跟 `if T.cuda.elect_sync():` 的模式来发射 `Tx.apply` 和 `tcgen05.commit`。

**命名 Warpgroup 屏障（Named Warpgroup Barriers）。** `T.cuda.cta_sync()` 映射到 `__syncthreads()`，要求 CTA 中的*每一个*线程都到达。一旦各个 Warpgroup 特化到不同的执行路径上，在某个 Warpgroup 分支内放置 `cta_sync()` 就会导致核函数死锁，因为其他 Warpgroup 永远不会到达该点。硬件提供了 16 个命名屏障（ID 从 0 到 15）；`T.cuda.warpgroup_sync(10)` 仅同步单个 Warpgroup 内的线程。可能同时处于活跃状态的独立同步必须使用互不相同的 ID（例如 `warpgroup_sync(wg_id + 10)`）。在前一次使用某 ID 的同步完成后，该 ID 可以被复用。详见 GEMM 进阶章节。

**内存栅栏（Fences）。** 栅栏用于确保生产者的写入顺序先于消费者（通常是异步引擎）的读取：

| 栅栏（Fence） | 保证的先后顺序 |
| :--- | :--- |
| `T.ptx.fence.proxy.async_.shared__cta()` | 确保线程对共享内存的写入先于异步代理（TMA 存储 / MMA）的读取 |
| `T.ptx.fence.mbarrier_init.release.cluster()` | 确保 mbarrier 初始化先于后续使用该屏障的到达（arrive）或等待（wait）操作 |
| `T.ptx.tcgen05.fence__after_thread_sync()` | `tcgen05` 回写路径上的保守定序栅栏（用于 TMEM 读回之前；TMA 到 MMA 路径上不需要） |

### 内联原始 CUDA

对于完全没有对应内联原语的操作，可以通过 `T.cuda.func_call(name, *args, SOURCE, ty=...)` 从源码字符串注入一个 `__device__` 函数：

```python
SRC = r"""
__device__ __forceinline__ float my_relu(float x) { return x > 0.f ? x : 0.f; }
"""

@T.function
def k(A: T.Tensor((256,), "float32"), B: T.Tensor((256,), "float32")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=[1], block=[256])); bx = T.cuda.block_idx("x"); tx = T.cuda.thread_idx("x")
    B[tx] = T.cuda.func_call("my_relu", A[tx], SRC, ty="float32")
```

该源码会被原样输出，并自动接好调用点：

```c++
__device__ __forceinline__ float my_relu(float x) { return x > 0.f ? x : 0.f; }
// ...
B_ptr[tx] = my_relu(A_ptr[tx]);
```

---

## 解析器工具

有若干辅助工具作用于**解析期（parse time）**（即 TVMScript 转换为 TIRx 的阶段），它们使你能够内联由 Python 计算得到的值、抽离可复用代码片段，以及打包解析器侧的状态对象。

### `T.meta_var` —— 保留 Python 元数据

`T.meta_var(x)` 原样返回 `x`。它适合保留解析器侧的句柄或由 Python 元数据构成的元组。它不会绕过常规的赋值规则：在 TVMScript 内部赋值的标量表达式仍会创建原生的 IR 值绑定。形状参数、指令宽度以及 TMA box 尺寸应当在 `@T.function` 外部的 Python 工厂函数中预先算好。

```python
widths = T.meta_var((32, 64))  # the tuple remains Python metadata
for j in T.unroll(widths[0]):
    acc[0] = acc[0] + A[tx, j]
```

普通的 `range(n)` 会创建一个顺序 TIRx 循环；`T.unroll(n)` 则将其标记为在降级阶段展开。`meta_var` 不会让一个运行时值在其输入变化时自动重新计算。对于持久化调度器（persistent scheduler），必须在每个任务循环内部、当前游标更新之后再计算 Tile 坐标。

### `@T.inline` —— 内联函数

`@T.inline` 定义的函数会在解析阶段于**每个调用点直接内联展开**——生成的目标代码中不会出现函数调用。它遵循 Python 的词法作用域（LEGB）以及延迟绑定规则，因此函数参数会遮蔽（shadow）外层同名变量：

```python
@T.inline
def add_into(acc, x):
    acc[0] = acc[0] + x

add_into(acc, A[tx, j])       # inlined -> acc[0] = acc[0] + A[tx, j]
```

### `@T.meta_class` —— 解析器侧状态对象

`@T.meta_class` 用于标记一个普通 Python 类，使其**实例成为解析器元值（parser meta values）**：实例的属性字段可以持有缓冲区和标量，从而将相关的内存分配与状态打包到同一个对象中并在核函数体内使用。

请在 `@T.function` 外部定义 `State`，然后在已经分配好 `smem` 的核函数体内实例化它并使用其字段：

```python
@T.meta_class
class State:
    def __init__(self, smem):
        self.acc = T.bind_(T.alloc_local([1], "float32"))
        self.buf = T.bind_(T.decl_tensor(smem, ty_args=[
            T.Tensor((64,), "float16", scope="shared.dyn")]))

s = State(smem.ptr_to([0]))
s.acc[0] = T.float32(0.0)     # use its fields like ordinary buffers
# ... s.buf[i] ...
```

这种方式非常适合将核函数的流水线状态（屏障、累加器、暂存视图）组织在一起，避免在函数体中到处透传大量零散局部变量。

### `T.constexpr`

使用 `T.constexpr` 注解的参数会由 `@T.jit` 的 `.specialize(...)` 在特化阶段固定下来。在函数体内，`if T.constexpr(condition)` 会在解析期按 Python 条件静态选择分支。它适用于已知的特化标志，例如 FA4 中的 `is_causal`。而普通的 `if` 则会构造 IR 控制流并同时解析两个分支。
