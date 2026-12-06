本精学版将完整的 TIRx 语言参考重构为一份**面向 GPU Kernel 工程师的快速检索手册与 CUDA C++ / PTX 映射总表**。你可以按需速查每一种数据类型、内存作用域、寻址代数、缓冲区元操作、控制流语义、硬件同步/栅栏指令以及解析期元编程工具，并借助展开的底层硬件状态机与推导避免常见的死锁、竞态与编译器降级陷阱。

## TIRx 到 CUDA / PTX 的三层映射总览

编写高性能 Blackwell / Hopper TIRx 核函数时，务必清晰区分三个时间/抽象层级：**解析期（Parse Time）**、**带类型 TIRx IR 层（Typed TIRx IR）**与**降级后的 CUDA C++ / 内联 PTX 层**。

```text
+------------------------------------------------------------------------------+
| 1. 解析期 (Parse Time / TVMScript -> TIRx)                                    |
|    T.meta_var   | @T.inline (LEGB 展开) | @T.meta_class (打包状态 + T.bind_) |
|    T.constexpr  | @T.jit.specialize(...) 静态剪枝                             |
+--------------------------------------+---------------------------------------+
                                       v
+------------------------------------------------------------------------------+
| 2. 带类型 TIRx IR 层 (Typed TIRx)                                             |
|    类型系统: PrimType(dtype) / PtrType(PrimType, scope) / TensorType          |
|    绑定语义: T.let -> 不可变 Bind (进入 arith::Analyzer)                      |
|             Scalar (x: T.int32) -> 1-elem local Tensor (可变 load/store)     |
|    内存模型: global / shared / shared.dyn (单 Arena) / local / tmem (列地址)  |
|    控制流:   if/else, T.if_then_else, serial/unroll/vectorized/grid, while   |
+--------------------------------------+---------------------------------------+
                                       v
+------------------------------------------------------------------------------+
| 3. CUDA C++ / 内联 PTX 产物 (nvcc / ptxas -> SASS)                            |
|    __shared__ / extern __shared__ + cuLaunchKernelEx(sharedMemBytes)          |
|    寄存器 SROA 提升 / *(float4*) 向量化访存 / __shfl_xor_sync                 |
|    bar.sync / elect.sync / mbarrier.* / fence.proxy.async / tcgen05.* / mapa  |
+------------------------------------------------------------------------------+
```

---

## 速查表 1：数据类型、类型系统与跨 CTA 指针重解释

### `dtype` → CUDA 类型完整映射

每一个标量或向量 `Expr` 均通过 `.ty` 暴露其高层类型 `PrimType`，通过 `.ty.dtype` 暴露其底层比特级类型 `dtype`；指针表达式的 `.ty` 则是 `PtrType(PrimType(dtype), scope)`。

| TIRx `dtype` / 类型 | 生成的 CUDA 类型 | 位宽 / 字节数 | 典型工程用途与硬件映射 |
| :--- | :--- | :--- | :--- |
| `float32` | `float` | 32 bit (4 B) | FP32 累加器、Softmax / Epilogue 标量计算 |
| `float16` | `half` | 16 bit (2 B) | Tensor Core FP16 输入输出矩阵分块 |
| `bfloat16` | `nv_bfloat16` | 16 bit (2 B) | Tensor Core BF16 训练/推理主流精度 |
| `int32` | `int` | 32 bit (4 B) | 索引、循环计数器、相位跟踪器 |
| `uint8` | `uchar` | 8 bit (1 B) | 字节级原始缓冲、量化权重/缩放因子 |
| `bool` | `bool` | 1 bit (逻辑) / 1 B | 谓词掩码、条件分支与选举结果 |
| `float8_e4m3fn` | FP8 E4M3 类型 | 8 bit (1 B) | Hopper / Blackwell FP8 Tensor Core 输入 |
| `float4_e2m1fn` | FP4 E2M1 类型 | 4 bit (0.5 B) | Blackwell NVFP4 / MXFP4 低精度矩阵乘 |
| `float32x4`（及其他向量 `dtype`） | `float4`（对应 CUDA 向量类型） | 128 bit (16 B) | 单条 `LDG.E.128` / `STG.E.128` 向量化访存寄存器 |
| `PtrType(PrimType(T), scope)` | `T*`（附带作用域语义） | 64 bit（global）/ 32 bit（shared 等） | `B.data`、`B.ptr_to(...)`、`T.reinterpret` 输出 |

<div class="callout" markdown="1">
**向量化访存零拷贝写法：** 直接在 `T.alloc_local((1,), "float32x4")` 声明 `float4` 寄存器，并对 `global` 指针声明 `float32x4` 视图（`A4 = T.decl_tensor(A.data, ty_args=[T.Tensor((N // 4,), "float32x4")])`）。执行 `v[0] = A4[tx]` 与 `O4[tx] = v[0]` 时，CUDA 代码生成器会直接发射：

```c++
v_ptr[0]                   = *(float4*)(A_ptr + tx * 4);
*(float4*)(O_ptr + tx * 4) = v_ptr[0];
```

这保证编译器生成 16 字节对齐的宽指令，避免逐标量拆包。
</div>

### 指针（`handle`）规则与跨 CTA 集群重解释流水线

- 缓冲区是类型为 `TensorType` 的 `Var`，其 `.data` 投射出的指针 `Expr` **不可变**（不必是 `Var`）。
- 指针绑定**不可重新赋值**；更换指针必须绑定到新名称（未加类型注解赋值会创建不可变 `Bind`）。
- **跨 CTA 地址重解释（Cluster Shared Memory）：** 当通过 PTX `mapa` 指令获取同一 Cluster 内另一 CTA（例如 CTA 0）的 `mbarrier` 共享内存地址时，需要完成“原始 64 位整数 → 带作用域指针 → 张量视图”的三步转换：

```text
mbar.ptr_to([0])  ──[T.ptx.mapa.u64(..., cta_rank=0)]──>  mapped[0] : uint64 (local)
                                                               │
                                   T.reinterpret(..., ty=PtrType("uint64", "shared"))
                                                               │
                                                               v
                                             ptr : PtrType(PrimType("uint64"), "shared")
                                                               │
                          T.decl_tensor(ptr, ty_args=[T.Tensor((1,), "uint64", scope="shared", layout="default")])
                                                               │
                                                               v
                                           remote_mbar : TensorType((1,), "uint64", shared)
```

---

## 速查表 2：内存作用域、寻址代数与缓冲区 API

### 五大内存作用域（Scope）全景对比

| `scope` | 推荐创建 / 声明 API | 生成的 CUDA / PTX | 物理存储与可见性 | 核心硬件与编译器约束 |
| :--- | :--- | :--- | :--- | :--- |
| `"global"` | 参数注解 `T.Tensor(...)` / `T.decl_tensor` | `T* __restrict__` | 设备 HBM/GDDR，全 Grid 可见 | 建议标注 `align=16` 以支持向量化加载 |
| `"shared"` | `T.alloc_shared(shape, dtype)` | `__shared__ alignas(64) T x[N];` | SM 片上 SMEM，CTA 内共享 | 大小必须在编译期静态确定 |
| `"shared.dyn"` | 单次 `T.alloc_tensor(..., scope="shared.dyn")` + `T.decl_tensor` 或 `SMEMPool` | `extern __shared__ __align__(64) T smem[];` | SM 片上 SMEM，启动期定大小 | **每个核函数严格仅允许一次 `alloc_tensor`**；其余均为字节偏移视图 |
| `"local"` | `T.alloc_local(shape, dtype)` / `T.local_scalar` / `x: T.int32 = 0` | `alignas(64) T r_ptr[N];` | 线程私有寄存器（静态索引）或 Local Memory（动态索引/溢出） | 静态索引经 `nvcc`/`ptxas` SROA 提升至寄存器，`alignas(64)` 无性能代价 |
| `"tmem"` | `tcgen05.alloc` + `T.cuda.decl_tmem(col_addr, ...)` | `tcgen05.alloc` / `ld` / `st` / `cp` / `mma` / `dealloc` | Blackwell SM 专用 Tensor Memory（512 列） | **不可直接指针寻址**；必须显式单 Warp 分配并最终释放；视图使用 `.sub[...]` 切片 |

### 非 TMEM 缓冲区的统一寻址公式与 Layout 实例化

对任何基于指针的缓冲区（`global`、`shared`、`shared.dyn`、`local`），张量对象本质上是“基址指针 + 形状/布局元数据”，其逻辑坐标 $\mathbf{c} = (i_0, i_1, \dots)$ 到物理元素地址的映射严格满足：

$$\text{addr}\big(\text{buffer}[\mathbf{c}]\big) = \text{buffer.data} + \text{elem\_offset} + \text{layout.apply}(\mathbf{c},\; \text{shape})[\text{"m"}]$$

其中 $\text{layout.apply}(\cdot)[\text{"m"}]$ 表示按内存轴（memory axis `"m"`）投影出的线性元素偏移量。以 $4 \times 8$ 的 `float32` 缓冲区执行相同逻辑语句 `B[i, j] = A[i, j] + 1` 为例，仅改变声明元数据即可得到完全不同的 CUDA 索引算术：

| 声明意图 | TIRx `T.decl_tensor` 写法 | `layout` / 字节偏移 | 生成的 CUDA 索引表达式 |
| :--- | :--- | :--- | :--- |
| 默认行主序（Row-major） | `T.Tensor((4, 8), "float32", scope="global")` | `layout="default"`（步长 `(8, 1)`） | `B_ptr[((i * 8) + j)]` |
| 列主序（Col-major） | `layout=TileLayout(S[(4, 8):(1, 4)])` | 步长 `(1, 4)` | `B_ptr[((j * 4) + i)]` |
| 偏移视图（Shifted View） | `T.ptr_byte_offset(p, 64 * 4, ty=T.Ptr("float32", "global"))` | 基址前移 256 B（64 个元素） | `B_ptr[(((i * 8) + j) + 64)]` |
| 行填充步长 16（Padded Stride） | `layout=TileLayout(S[(4, 8):(16, 1)])` | 步长 `(16, 1)` | `B_ptr[((i * 16) + j)]` |

### 动态共享内存启动协议与 `SMEMPool` 速查

1. **自动启动参数传递机制：** 当核函数包含 `scope="shared.dyn"` 分配时（例如 128 个 `float32` = 512 B），编译器会自动在设备核函数的 `tirx.kernel_launch_params` 属性末尾追加 `"tirx.use_dyn_shared_memory"`，并在主机端启动调用 `T.call_packed(..., gridDim.x, blockDim.x, 512)` 的末尾传入总字节数，最终在运行时填入 `cuLaunchKernelEx` 的 `config.sharedMemBytes`。开发者**无需**手写该字节数。
2. **`SMEMPool` 内存池常用接口：**
   - `pool = SMEMPool()`：创建基于 `shared.dyn` 单一 Arena 的递增式（bump）分配器。
   - `pool.alloc(shape, dtype, align=128)`：按指定对齐（如 128 B 对齐 TMA/Swizzle）切分共享内存分块。
   - `pool.alloc_tcgen05_mma_AB(shape, dtype)`：自动推断并构造兼容 Blackwell `tcgen05` MMA 的 Swizzle 布局分块。
   - `pool.move_base_to(offset)`：回退游标，在生命周期不重叠的阶段（例如 Mainloop → Epilogue）复用同一片 SMEM 空间。
   - `pool.commit()`：锁定并固化整个 Arena 的最终总字节大小（亦可预留存放 TMEM 列地址的共享内存槽位）。

### `T.alloc_local((1,), ...)` vs 可变标量 vs `T.let` 三方对比

| 特性维度 | 单元素局部缓冲区 `p = T.alloc_local((1,), "int32")` | 可变标量 `p: T.int32 = 0` / `T.local_scalar("int32")` | 不可变绑定 `n: T.let = M * K` / `T.let[T.int32]` |
| :--- | :--- | :--- | :--- |
| **TIRx IR 形态** | `TensorType((1,), "int32", "local")` | **与左列结构完全相同**（`assert_structural_equal` 通过） | 标量 `Var` + 单个 `Bind` 节点（非缓冲区） |
| **读写语法** | `p[0] = 0; p[0] += 1` | `p = 0; p += 1`（解析期自动补 `[0]` 语法糖） | 仅定义时赋值一次，后续只读 |
| **作用域选择** | `alloc_local` / `alloc_shared` | `T.local_scalar` / `T.shared_scalar` / `T.alloc_scalar` | 纯值，无物理内存分配 |
| **生成的 CUDA** | `alignas(64) int p_ptr[1];`（经 SROA 入寄存器） | 同左 | `int half = m * 2;`（常直接被内联替换或 CSE） |
| **`arith::Analyzer` 传播** | 不可传播（视为可变内存 load `buf[0]`） | 同左（无法保留范围与模集合） | **`Analyzer::Bind` 完整传播**常量界、整除性与对齐 |
| **适用场景** | 显式数组化局部状态、传给 PTX 输出参数 | `while` 循环计数器、mbarrier `phase`、累加器 | 派生常量、步长/对齐因子、越界消除前提条件 |

<div class="callout" markdown="1">
**关于 `alignas(64)` 与 SROA 的工程事实：** TIRx 缓冲区的 `data_alignment` 默认采用 `runtime::kAllocAlignment`（64 字节），因此代码生成器会在 `local` 数组声明上打印 `alignas(64)`。只要数组下标在编译期可静态解析（如 `T.unroll` 展开后的 `r[0..3]` 或标量 `p[0]`），`nvcc`/`ptxas` 会通过聚合体标量替换（SROA）直接将其提升到物理寄存器，不会占用可寻址的 Local Memory，该对齐标注是完全零开销的。仅当动态索引导致数组真正溢出至 Local Memory 时才会产生过度对齐。
</div>

### Blackwell Tensor Memory（`tmem`）生命周期状态机

TMEM 不支持普通指针读写，只能由 `tcgen05` 指令族（`mma` / `ld` / `st` / `cp`）访问，并遵循严格的 4 阶段 Warp 统一生命周期：

```text
[Stage 1: 单 Warp 分配]
  addr = T.alloc_shared((1,), "uint32")
  if warp_id == alloc_warp:
      tcgen05.alloc.cta_group::{g}.sync.aligned.shared::cta.b32(&addr[0], 512)
       │
       v  T.cuda.cta_sync()  ── 确保所有 Warp 看到写入 SMEM 的列地址 addr[0]
[Stage 2: 视图声明与零拷贝切片]
  acc  = T.cuda.decl_tmem(addr[0], ty_args=[T.Tensor((CTA_M, 512), "float32", scope="tmem", layout=tmem_layout)])
  acc0 = acc.sub[:, :128]     # 列区间 [0, 128)   ── 共享同一 TMEM 分配
  acc1 = acc.sub[:, 128:256]  # 列区间 [128, 256) ── 共享同一 TMEM 分配
       │
       v  执行全部 tcgen05.mma / ld / st / cp 并等待完成
       v  T.cuda.cta_sync()  ── 确保所有 Warp 结束对 TMEM 的读写访问
[Stage 3: 归还许可并释放 (由同一 alloc_warp 执行)]
  if warp_id == alloc_warp:
      tcgen05.relinquish_alloc_permit.cta_group::{g}.sync.aligned()
      tcgen05.dealloc.cta_group::{g}.sync.aligned.b32(addr[0], 512)
```

### 零拷贝缓冲区元操作 API 速查表

下列方法**仅修改编译期元数据或地址表达式**，本身不产生任何运行时数据拷贝：

| API 调用 | 语义说明 | 生成的 CUDA 等价形式 |
| :--- | :--- | :--- |
| `B.data` | 获取带类型的基址指针 `Expr` | `B_ptr` |
| `B.ptr_to([i, j])` | 取指定逻辑元素的地址（`address_of`），用于传参给内联原语/函数 | `&B_ptr[...]` |
| `T.decl_tensor(A.data, ty_args=[T.Tensor((N//4,), "float32x4")])` | 构造向量化访问视图 | `*(float4*)(A_ptr + tx * 4)` |
| `A.view(64, 4)` | 改变逻辑形状（或指定新 `layout=`），共享底层存储 | `A2_ptr[tx * 4 + j]` |
| `A2.permute(1, 0)` | 交换轴顺序（转置布局步长），共享底层存储 | `At_ptr[(j * 4) + i]` |
| `R_flat = T.decl_tensor(R.data, ty_args=[T.Tensor((8,), "float32", scope="local", layout="default")])` | 将含线程轴布局（如 `1 @ laneid`）的分布式 `local` 张量重解释为当前 Lane 的私有稠密寄存器视图（可再 `.view(2, 4)`） | `alignas(64) float R_flat_ptr[8];` |

---

## 速查表 3：控制流原语与一致/发散执行安全矩阵

### 控制流原语 → CUDA 映射表

| TIRx 控制流写法 | 语义与注意事项 | 生成的 CUDA 形式 |
| :--- | :--- | :--- |
| `if cond: ... else: ...` | 显式分支；支持 `tx < 128` 线程守卫或 `T.cuda.elect_sync()` | `if (cond) { ... } else { ... }` |
| `T.if_then_else(cond, a, b)` | 表达式级无显式控制流选择（具体机器指令由后端决定） | `(cond) ? a : b` |
| `for i in range(n):` / `T.serial(n)` | 顺序循环（`ptxas` 仍可能自动展开）；支持 `break`/`continue` | `for (int i = 0; i < n; ++i)` |
| `for i in T.unroll(n):` | 编译期完全展开为直线型顺序语句（无循环指令） | $n$ 条顺序展开语句 |
| `for i in T.vectorized(n):` | 向量化循环（用于生成宽向量指令） | 向量化访存/算术语句 |
| `for i, j in T.grid(8, 8):` | 多维嵌套循环简写 | 嵌套 `for` 循环 |
| `while cond:` | 条件循环；计数器必须使用可变标量（如 `i: T.int32 = 0`） | `while (1) { if (!(i_ptr[0] < 64)) break; ... }` |

### Uniform vs. Divergent 控制流安全矩阵

| 操作 | 允许线程/Warpgroup 发散？ | 错误放置在发散分支内的后果 | 正确工程实践 |
| :--- | :--- | :--- | :--- |
| 普通算术、全局/局部访存 | 允许 | 无（仅可能影响 SIMT 吞吐） | 直接用 `if tx < 128:` 等守卫 |
| `T.cuda.cta_sync()` (`__syncthreads()`) | **禁止**（全 CTA 必须一致到达） | 其他线程/Warpgroup 永不到达 → **永久死锁** | 放在全 CTA 统一路径；单 WG 同步改用 `warpgroup_sync(id)` |
| `T.cuda.warpgroup_sync(id)` | 允许不同 WG 走不同分支，但**该 WG 内 128 线程必须一致到达** | 同 WG 内发散 → 死锁；并发复用同 ID → 同步错乱 | 为并发活跃的 WG 分配独立 ID（如 `wg_id + 10`） |
| `MBarrier.init()`（高层封装） | **禁止嵌套在排除 `threadIdx.x == 0` 的发散分支中** | 内部隐含 `if (threadIdx.x < 1)` 守卫，被外层过滤导致屏障未初始化 → **unspecified launch failure** | 在 CTA 统一路径调用 `MBarrier.init()` |
| `T.ptx.mbarrier.init.shared__cta.b64` | 需由调用方主动收窄为单线程 | 无自动守卫；多线程并发重复初始化 → 状态损坏 | 显式包裹在单线程守卫（如 `if warp_id == 0: if T.cuda.elect_sync():`）中 |

---

## 速查表 4：CUDA C++ / PTX 内联原语总表与硬件状态机

### 核心 TIRx → CUDA C++ / PTX 映射总表

| 分类 | TIRx 原语 / 写法 | 生成的 CUDA / PTX 目标 | 关键语义与参数说明 |
| :--- | :--- | :--- | :--- |
| **线程坐标** | `T.cuda.block_idx("x")` / `thread_idx("x")` / `warp_id()` / `lane_id()` | `blockIdx.x` / `threadIdx.x` / Warp ID / Lane ID | 与 `T.device_entry(launch=T.cuda.LaunchConfig(grid=..., block=...))` 配套 |
| **块级同步** | `T.cuda.cta_sync()` | `__syncthreads()` (`bar.sync 0`) | 同步整个 CTA 全部线程，严禁放在发散分支 |
| **Warp 同步** | `T.cuda.warp_sync()` | `__syncwarp()` (`bar.warp.sync`) | 同步当前 Warp 内线程 |
| **Warpgroup 同步** | `T.cuda.warpgroup_sync(id)` | `bar.sync id, 128`（命名屏障） | 硬件提供 16 个命名屏障（ID `0..15`），同步单个 WG |
| **单 Lane 选举** | `T.cuda.elect_sync()` | `elect.sync` | 仅在**当前 Warp 内**选出 1 个活跃 Lane（不保证是 Lane 0） |
| **Mbarrier 初始化** | `T.ptx.mbarrier.init.shared__cta.b64(bar.data, count)` | `mbarrier.init.shared::cta.b64` | 初始化位于 SMEM 的 64 位 mbarrier，设置期望到达数 `count` |
| **Mbarrier 等待** | `T.cuda.mbarrier_wait(bar.data, phase)` | `mbarrier.try_wait.parity.*` 自旋等待 | 阻塞直至屏障内部相位 $\neq$ 传入的 `phase`；返回后需 `phase ^= 1` |
| **Warp Shuffle** | `T.gpu_warp_shuffle_xor(0xFFFFFFFF, val, delta, 32, 32)` | `__shfl_xor_sync(0xFFFFFFFF, val, delta, 32)` | 与 `lane_id ^ delta` 交换寄存器值，构建蝴蝶归约 |
| **异步代理栅栏** | `T.ptx.fence.proxy.async_.shared__cta()` | `fence.proxy.async.shared::cta` | 保证线程（generic proxy）写 SMEM 先于异步代理（TMA store / MMA）读 SMEM |
| **屏障初始化栅栏** | `T.ptx.fence.mbarrier_init.release.cluster()` | `fence.mbarrier_init.release.cluster` | 保证 mbarrier 初始化对 Cluster 内后续 arrive / wait 可见 |
| **TMEM 回写栅栏** | `T.ptx.tcgen05.fence__after_thread_sync()` | `tcgen05.fence::after_thread_sync` | `tcgen05` 回写路径保守定序栅栏（用于 TMEM 读回前；TMA→MMA 路径不需要） |
| **集群地址映射** | `T.ptx.mapa.u64(dst, smem_ptr, cta_rank)` | `mapa.u64` | 将本 CTA SMEM 地址映射为同 Cluster 内目标 `cta_rank` 的地址 |
| **TMEM 生命周期** | `T.ptx["tcgen05.alloc.cta_group::{g}.sync.aligned.shared::cta.b32"]`<br>`T.ptx["tcgen05.relinquish_alloc_permit.cta_group::{g}.sync.aligned"]`<br>`T.ptx["tcgen05.dealloc.cta_group::{g}.sync.aligned.b32"]` | 对应同名 `tcgen05.*` PTX 指令 | Warp 统一预留/归还许可/释放 Blackwell TMEM 列 |
| **其他硬件指令族** | `T.ptx.*` / `T.cuda.*` 下的 `cp.async`（LDGSTS）、`cp.async.bulk.tensor`（TMA）、`ldmatrix` / `stmatrix`、`tcgen05.*`（Blackwell MMA）、`atomic_add`、`fence` | 对应同名 PTX / CUDA 指令 | 详见 `tvm_tirx.backend.cuda` 后端 API |
| **原始 CUDA 注入** | `T.cuda.func_call(name, *args, SOURCE, ty=...)` | 原样发射 `__device__` 函数并生成 `name(args...)` 调用 | 无对应内联原语时的终极逃生通道 |

### 四大同步机制的硬件不变量与防错要点

#### 1. Mbarrier 相位翻转状态机（Phase-Flip Invariant）

Mbarrier 内部维护一个 1-bit 相位位 $p_{\text{hw}} \in \{0, 1\}$（初始化后为 $0$）。每当该屏障的期望到达计数（arrive count + tx-bytes）归零并完成一次阶段转换时，硬件自动翻转 $p_{\text{hw}} \leftarrow p_{\text{hw}} \oplus 1$。

- **等待谓词：** `T.cuda.mbarrier_wait(bar, phase)` 的阻塞条件是 $p_{\text{hw}} == \text{phase}$，放行条件是 $p_{\text{hw}} \neq \text{phase}$。
- **循环不变量：** 消费者本地维护标量 `phase: T.int32 = 0`，每次 `mbarrier_wait` 返回后**必须立刻执行 `phase ^= 1`**。

```text
迭代 k      | 等待前 p_hw | 传入 phase | 异步完成翻转后 p_hw | wait 返回条件 (p_hw != phase) | 返回后操作
------------+-------------+------------+---------------------+-------------------------------+------------
k = 0 (初始)|      0      |     0      |      0 -> 1         | 1 != 0  (放行!)               | phase ^= 1 (变 1)
k = 1       |      1      |     1      |      1 -> 0         | 0 != 1  (放行!)               | phase ^= 1 (变 0)
k = 2       |      0      |     0      |      0 -> 1         | 1 != 0  (放行!)               | phase ^= 1 (变 1)
[反例: k=1 忘翻转]  1     |     0 (错) |  (生产者尚未完成!)   | 1 != 0  (立即误放行 -> 脏读!)  | 数据静默损坏!
```

#### 2. `T.cuda.elect_sync()` 两级选举守卫

`elect.sync` 的硬件语义是“在当前 Warp 的活跃掩码中选出 1 条 Lane 返回真”，因此一个含 4 个 Warp 的 CTA 若直接写 `if T.cuda.elect_sync():`，会有 **4 个线程**（每个 Warp 各 1 个）同时执行！在发射单次 TMA（`Tx.apply`）或单次 `tcgen05.commit` 时，必须使用两级守卫将其精确收窄为 CTA 唯一线程：

```python
if warp_id == 0:
    if T.cuda.elect_sync():
        # 严格仅有 1 个线程到达此处（但不假定其一定是 lane 0）
        ...
```

#### 3. 命名 Warpgroup 屏障（16 槽位分配纪律）

硬件共提供 16 个命名屏障（ID `0..15`）。当 Warp Specialization 将不同 Warpgroup 分配到不同任务分支（如 Producer WG vs Consumer WG 0 / WG 1）时：
- **严禁**在分支内调用 `T.cuda.cta_sync()`；
- 每个独立 Warpgroup 调用 `T.cuda.warpgroup_sync(barrier_id)`；
- 若多个 Warpgroup 的同步在时间上可能重叠，必须分配互不冲突的 ID（如 `warpgroup_sync(wg_id + 10)`）；仅当上一次使用某 ID 的同步彻底完成后，方可复用该 ID。

#### 4. 三大内存栅栏（Fence）的精确作用边

- **线程写 SMEM → 异步引擎读 SMEM**：必须插入 `T.ptx.fence.proxy.async_.shared__cta()`，跨越通用内存代理（Generic Proxy）到异步代理（Async Proxy，供 TMA Store 或 MMA 消费）的可见性边界。
- **初始化 mbarrier → Cluster 内到达/等待**：初始化完成后插入 `T.ptx.fence.mbarrier_init.release.cluster()`，保证屏障初始元数据对整个 Cluster 可见。
- **TMEM 读回边**：在 `tcgen05` 回写后、线程从 TMEM 读回寄存器前，插入保守定序栅栏 `T.ptx.tcgen05.fence__after_thread_sync()`（注意：TMA → MMA 路径不需要此栅栏）。

### Warp Butterfly All-Reduce（`T.gpu_warp_shuffle_xor`）位级展开

在 32 线程 Warp 中，执行 5 轮步长 $\Delta \in \{16, 8, 4, 2, 1\}$ 的 `v[0] += T.gpu_warp_shuffle_xor(0xFFFFFFFF, v[0], delta, 32, 32)`，每一轮都将 lane 编号按第 $\log_2 \Delta$ 位翻转配对求和：

$$\text{Round } r \;(\Delta = 2^{4-r}): \quad v[\ell] \leftarrow v[\ell] + v[\ell \oplus \Delta], \quad \forall \ell \in [0, 31]$$

经过 $\log_2 32 = 5$ 轮后，32 条 Lane 的本地寄存器均持有完整的全 Warp 总和 $\sum_{\ell=0}^{31} v_0[\ell]$（在参考示例中 $v_0[\ell] = 31 - \ell$，最终所有 Lane 均得到 $\sum_{k=0}^{31} k = \frac{31 \times 32}{2} = 496$），全程无 SMEM 访存且无需额外同步。

---

## 速查表 5：解析期（Parse-Time）元编程工具对比

| 工具 | 作用阶段 | 核心语义 | 生成的 IR 产物 | 工程使用要点与常见误区 |
| :--- | :--- | :--- | :--- | :--- |
| `T.meta_var(x)` | 解析期 | 原样返回 Python 对象 `x`，保留解析期句柄或元组元数据 | **无**（在解析期直接使用其 Python 值，如喂给 `T.unroll(widths[0])`） | 不会绕过 TVMScript 常规标量赋值规则；**不会**让运行时值随输入更新自动重算（持久化调度器必须在游标更新后的任务循环体内重算 Tile 坐标）；形状/指令宽度/TMA Box 应在 `@T.function` 外部工厂函数预计算 |
| `@T.inline` | 解析期 | 在每个调用点把函数体直接内联展开 | 展开后的 TIRx 语句（**无设备函数调用**） | 遵循 Python 词法作用域（LEGB）与延迟绑定；参数名会遮蔽外层同名变量 |
| `@T.meta_class` | 解析期 | 标记普通 Python 类，其实例作为解析期元值聚合多个缓冲区/标量 | 实例字段通过 `T.bind_(...)` 绑定为普通 IR 缓冲区/标量，无类对象开销 | 必须在 `@T.function` **外部**定义类，在核函数**内部**实例化（例如将已分配的 `smem.ptr_to([0])` 传入构造流水线 `State`） |
| `T.constexpr` | 特化期 / 解析期 | 标注由 `@T.jit.specialize(...)` 固定的编译期常量；`if T.constexpr(cond):` 静态选分支 | **仅保留被选中的那一条分支**（另一分支不解析、不进入 IR） | 适合 `is_causal` 等已知特化开关；与之相对，普通 `if` 会生成 IR 控制流并同时解析两条分支 |

---

## 深度推导与工程自测

{% details 深度推导 1：为什么索引派生量应优先用 `T.let` 而非可变标量？ %}
**问题：** 假设在核函数中需要频繁使用 `row_base = (bx * 128 + tx) * 4` 来访问全局内存，以下两种写法生成的 PTX/CUDA 质量有何本质区别？

- 写法 A（可变标量）：`row_base: T.int32 = (bx * 128 + tx) * 4`
- 写法 B（不可变绑定）：`row_base: T.let = (bx * 128 + tx) * 4`

**推导与分析：**
1. **IR 语义差异：**
   - 写法 A 在解析期等价于 `row_base = T.alloc_local((1,), "int32"); row_base[0] = (bx * 128 + tx) * 4`。后续每次读取 `row_base` 在 TIRx 中都是一次 `BufferLoad(row_base, [0])`。
   - 写法 B 创建单个 `Bind(row_base, (bx * 128 + tx) * 4)` 节点，`row_base` 是不可变标量 `Var`。
2. **`arith::Analyzer` 信息传播：**
   - 当编译器化简 `Bind` 时，会调用 `arith::Analyzer::Bind(row_base, (bx * 128 + tx) * 4)`。分析器立即推导出该变量的**模集合（Modular Set）**满足 $\text{row\_base} \equiv 0 \pmod 4$（16 字节对齐，若元素为 `float32`），并保留其精确值域边界。
   - 在下游的越界检查消除、自动向量化与对齐验证 Pass 中，编译器能证明 `&A[row_base]` 是 16 字节对齐的，从而安全触发 `float4` 向量化访存或消去冗余边界判断。
   - 相反，写法 A 中的 `BufferLoad` 属于可变内存语义，分析器无法假设其值恒定，模集合退化为无约束状态（$\text{coeff}=1, \text{base}=0$），可能导致向量化失败或多余的边界判断残留。
3. **工程结论：** 凡是定义后不再修改的派生常量、步长、基址偏移，一律使用 `T.let`（或未注解的不可变绑定）；仅在确实需要跨循环更新状态（如 `while` 计数器、`mbarrier` 的 `phase`、运行累加器）时使用可变标量。
{% enddetails %}

{% details 深度推导 2：两类典型同步 Bug 诊断（`MBarrier.init()` 发散嵌套 & 忘记 `phase ^= 1`） %}
**场景 A：** 工程师在 Warp Specialized 核函数中写下：
```python
if wg_id == 1:
    mbar.init()
```
核函数运行时报 `unspecified launch failure` 或随机挂起。原因是什么？如何修复？

**场景 B：** 在 $K$-loop 流水线中，生产者每轮向 SMEM 加载一个分块并触发 `mbar` 到达，消费者执行 `T.cuda.mbarrier_wait(mbar.data, phase)`，但漏写了 `phase ^= 1`。会在第几轮出错？表现为何种现象？

**完整解析：**
- **场景 A 根因：** 高层封装 `MBarrier.init()` 内部隐式插入了单线程守卫 `if (threadIdx.x < 1)`（即仅 `threadIdx.x == 0` 执行初始化）。而 `wg_id == 1` 对应的线程范围是 `threadIdx.x in [128, 255]`，两者交集为**空集**！因此整个 CTA 没有任何线程执行屏障初始化，后续对该未初始化 SMEM 槽位发起 TMA/arrive/wait 将触发硬件异常。
  - **修复方案：** 要么将 `mbar.init()` 移到 CTA 统一控制流路径中，要么在明确选定的单线程守卫下调用原始内联原语 `T.ptx.mbarrier.init.shared__cta.b64(mbar.data, arrive_count)`，并在之后发出 `T.ptx.fence.mbarrier_init.release.cluster()` 与同步。
- **场景 B 根因：**
  - 第 0 轮（$k=0$）：初始 $p_{\text{hw}} = 0$，传入 `phase = 0`。消费者阻塞等待，直到第 0 轮生产者完成将 $p_{\text{hw}}$ 翻转为 $1$；此时 $p_{\text{hw}} \neq \text{phase}$（$1 \neq 0$），等待正常放行。
  - 第 1 轮（$k=1$）：由于漏掉 `phase ^= 1`，消费者仍传入 `phase = 0`，而此时硬件上的 $p_{\text{hw}}$ 依然是上一轮留下的 $1$！条件 $1 \neq 0$ **立即成立**，`mbarrier_wait` 不等待第 1 轮生产者完成就瞬间返回。消费者直接读取尚未写入（或正在写入）的 SMEM，造成典型的**静默数据损坏（Silent Data Corruption）**而非死锁。
{% enddetails %}

{% details 深度推导 3：动态共享内存字节偏移与 `mapa.u64` 跨 CTA 视图计算演练 %}
**题目：** 一个核函数在 `shared.dyn` Arena 中依次放置：
1. `As`：形状 `(64, 64)`，dtype `"float16"`，对齐 128 B；
2. `Bs`：紧随 `As` 之后，形状 `(64, 64)`，dtype `"float16"`，对齐 128 B；
3. `mbar`：紧随 `Bs` 之后，形状 `(1,)`，dtype `"uint64"`，对齐 8 B。

求：(a) 手动声明时 `Bs` 与 `mbar` 传给 `T.ptr_byte_offset` 的字节偏移量；(b) 主机端 `cuLaunchKernelEx` 最终传入的 `config.sharedMemBytes` 至少是多少字节；(c) 若 CTA 1 要向 CTA 0 的 `mbar` 发起远程操作，写出完整的 `mapa.u64` 重解释链路。

**解答：**
- **(a) 字节偏移量计算：**
  - `As` 大小：$64 \times 64 \times 2\text{ B} = 8192\text{ B}$（已是 128 的整数倍）。因此 `Bs` 的字节偏移量为 `8192`。
  - `Bs` 大小：$64 \times 64 \times 2\text{ B} = 8192\text{ B}$。因此 `mbar` 的字节偏移量为 $8192 + 8192 = 16384\text{ B}$（满足 8 B 对齐）。
- **(b) `config.sharedMemBytes`：**
  - `mbar` 占用 $1 \times 8\text{ B} = 8\text{ B}$，总字节数至少为 $16384 + 8 = 16392\text{ B}$（若使用 `SMEMPool`，`pool.commit()` 会自动按总大小分配单一 `shared.dyn` Arena，并通过 `"tirx.use_dyn_shared_memory"` 标记自动将该字节数作为最后一个参数传递给核函数启动器）。
- **(c) 跨 CTA `mapa.u64` 重解释链路：**
  ```python
  from tvm_tirx.ir import PtrType

  mapped = T.alloc_local((1,), "uint64")
  T.ptx.mapa.u64(mapped[0], mbar.ptr_to([0]), T.uint32(0))
  ptr = T.reinterpret(mapped[0], ty=PtrType("uint64", "shared"))
  remote_mbar = T.decl_tensor(ptr, ty_args=[T.Tensor(
      (1,), "uint64", scope="shared", layout="default")])
  ```
  注意 `ptr` 是不可变指针 `Bind`，不可重新赋值；若需映射另一个 CTA（例如 CTA 2），必须使用新名称并重新声明视图。
{% enddetails %}
