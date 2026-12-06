本附录介绍 TIRx 编译器如何将手写的模块降级（lower）为 CPU 端启动器（launcher）与 GPU 设备端（device）代码。内容将沿着编译管线，从高层 TIRx 构造一路追踪至 Host/Device 分离与 CUDA 代码生成。

## TIRx Lowering 管线

`tvm.compile(mod, target, tir_pipeline="tirx")` 接收一个 TIRx 模块，最终生成两部分代码：负责准备参数并启动 GPU Kernel 的 CPU 端启动器，以及执行实际计算的 GPU Kernel。编译器通过一组按固定顺序排列的 Pass 来完成这一转换，每个 Pass 都会对 IR 执行特定的变换、校验或注解。

精确的 Pass 执行顺序定义在 Apache TVM 的 [`python/tvm/tirx/compilation_pipeline.py`](https://github.com/apache/tvm/blob/v0.26.0/python/tvm/tirx/compilation_pipeline.py) 中。

### 整体编译路径

`target` 用于标识目标硬件与代码生成后端。下面的示例采用 CUDA 作为设备端后端、LLVM 作为宿主机（host）端后端。`tvm.compile` 首先将该目标信息附加到模块上，然后运行模块级的 **tirx pipeline**。一旦管线将 CPU 端的宿主机函数与 GPU 端的设备端函数分离，两者会各自进入面向特定目标的终结化（finalization）路径，最后完成代码生成：

```text
authored TIRx
      │ BindTarget
      ▼
tirx_pipeline
(SplitHostDevice creates the two paths)
      ├── host PrimFunc   ──host finalization──▶ C/LLVM
      └── device PrimFunc ─device finalization─▶ CUDA
```

`PrimFunc` 是 TIR 对函数的表示形式。上方的 host `PrimFunc` 即 CPU 端启动器，而 device `PrimFunc` 即 GPU Kernel。`Finalization`（终结化）指在最终代码生成之前执行的最后一组面向特定目标的变换。

### `tirx_pipeline` 内部的 Pass 执行顺序

下表按执行顺序列出了管线中的全部 19 个步骤。ABI（Application Binary Interface，应用程序二进制接口）指函数之间的调用约定；表中的 ABI Pass 会将普通的 TIR 函数改写为运行时（runtime）可直接调用的形式。`PassContext` 用于保存编译器选项：例如可以禁用公共子表达式消除（CSE），也可以控制向量化（vectorization）与循环展开（unrolling）的相关行为。

| # | 类别 | Pass | 作用 |
| :-: | :--- | :--- | :--- |
| 1 | TIRx 降级 | `LowerTIRx` | 核心降级步骤——详见下文「`LowerTIRx` 内部实现」一节 |
| 2 | TIR 规范化 | `UnifyThreadBinding` | 合并等价的线程轴绑定，使每个 `threadIdx` / `blockIdx` 轴只声明一次 |
| 3 | TIR 规范化 | `StmtSimplify` | 化简 IR 中的算术表达式 |
| 4 | TIR 规范化 | `LowerTIRxOpaque` | 转换线程绑定循环、消除未加注解的单位循环（unit loop），并规范化循环 pragma |
| 5 | TIR 规范化 | `FlattenBuffer` | 将剩余的多维 TIR `BufferLoad` / `BufferStore` 访问展平为一维访问 |
| 6 | 计算合法化 | `BF16ComputeLegalize` | 当目标硬件缺乏原生 `bfloat16` 计算能力时，将运算提升为 `float32` 并改写为合法形式 |
| 7 | TIR 规范化 | `NarrowDataType(32)` | 在可证明安全的前提下，将索引表达式与循环变量窄化为 32 位 |
| 8 | 循环降级 | `VectorizeLoop` | 将 `T.vectorized` 循环降级为向量运算；当设置了 `tir.disable_vectorize` 时，改为将这些循环标量化 |
| 9 | 循环降级 | `UnrollLoop` | 展开标记了 `T.unroll` 的循环；普通定长循环仅在相应配置或 pragma 启用时才自动展开 |
| 10 | TIR 规范化 | `StmtSimplify` | 在向量化与循环展开暴露出更多常量后，再次执行表达式化简 |
| 11 | TIR 规范化 | `CommonSubexprElim` | 将重复出现的子表达式提升到临时变量中（若设置了 `tir.disable_cse_tir` 则跳过） |
| 12 | 计算合法化 | `FP8ComputeLegalize` | 当目标硬件缺乏原生 `float8` 计算能力时，将运算提升为受支持的数据类型（默认为 `float32`） |
| 13 | 校验与 ABI | `VerifyMemory` | 确保宿主机端代码不会直接解引用设备端内存 |
| 14 | 校验与 ABI | `AnnotateEntryFunc` | 将唯一函数，或多函数模块中唯一对外可见的 `PrimFunc`，标记为入口函数 |
| 15 | 校验与 ABI | `SplitHostDevice` | 识别设备端区域、拆分宿主机与设备端 `PrimFunc`，并将宿主机到设备端的调用降级为 Kernel 启动 ABI |
| 16 | 校验与 ABI | `LowerIket` | 在常规构建中移除 NVIDIA IKET 注解，或在启用 IKET 时将其降级以用于追踪（tracing） |
| 17 | 校验与 ABI | `MakePackedAPI` | 将宿主机函数改写为 TVM 运行时使用的打包函数（packed-function）ABI |
| 18 | 存储合法化 | `FP8StorageLegalize` | 当目标硬件缺乏原生 `float8` 存储支持时，使用 `uint8` 容器进行存储 |
| 19 | 存储合法化 | `BF16StorageLegalize` | 当目标硬件缺乏原生 `bfloat16` 存储支持时，使用 `uint16` 容器进行存储 |

### Host 端与 Device 端的终结化

上述 19 个步骤构成了 `tirx_pipeline`。在该模块级管线执行完毕后，`tvm.compile` 会针对不同类型的函数分别运行不同的终结化序列：

- **host**：`LowerTVMBuiltin`（降级 `tvm_*` 内建函数）、`LowerIntrin`（降级目标特定的内联原语 / intrinsics）
- **device**：`LowerWarpMemory`（将 warp 作用域的缓冲区降级为 shuffle 指令）、`StmtSimplify`、`LowerIntrin`

### `LowerTIRx` 内部实现

`LowerTIRx` 承担两项核心职责：为分块级（tile-level）操作选择具体实现，以及将逻辑数据布局转换为物理内存索引。其核心变换由以下两个顺序执行的 Pass 组成，定义在 Apache TVM 的 [`src/tirx/transform/lower_tirx.cc`](https://github.com/apache/tvm/blob/v0.26.0/src/tirx/transform/lower_tirx.cc) 中：

```text
LowerTIRx = Sequential([ TilePrimitiveDispatch, LowerTIRxCleanup ])
```

- **`TilePrimitiveDispatch`**：为分块操作选择具体实现。TIRx 将 `copy`、`gemm`、`reduction` 等操作表示为 `TilePrimitiveCall` 节点；该 Pass 为每个节点选定对应的后端实现。同时，它还会将 `T.cta_id` 和 `T.thread_id` 等抽象的执行作用域标识符转换为 Kernel 启动参数与线程绑定。
- **`LowerTIRxCleanup`**：将逻辑坐标映射为物理索引。它将受支持的逻辑布局（logical layout）应用到缓冲区访问上，从而让后续 Pass 可以直接基于具体的索引表达式进行变换与优化。

经过 `LowerTIRx` 之后，分块操作已被替换为选定的具体实现，逻辑布局已转化为物理索引，`T.cta_id` 与 `T.thread_id` 等抽象标识符也已变为线程绑定。此时 IR 中仍可能保留线程绑定循环以及 TIRx 特有的循环注解；`LowerTIRxOpaque` 会先对这些结构进行规范化，随后再由 `tirx.transform.FlattenBuffer` 展平普通的 TIR 缓冲区访问。

### 将简单 Kernel 编译为 CUDA

下面的 `scale` Kernel 演示了两项关键变换：`T.cta_id` 与 `T.thread_id` 如何转变为具体的线程标识符，以及单个 TIRx 函数如何被拆分为 CPU 端启动器与 GPU Kernel。该 Kernel 使用 4 个 CUDA 线程块（CTA）、每个 CTA 包含 256 个线程，共处理 1,024 个元素。

**1. TIRx 源码使用抽象线程标识符。**

```python
import tvm
from tvm.script import tirx as T

@T.prim_func
def scale(A_ptr: T.handle, B_ptr: T.handle):
    A = T.match_buffer(A_ptr, (1024,), "float32")
    B = T.match_buffer(B_ptr, (1024,), "float32")
    T.device_entry()
    bx = T.cta_id([4])
    tx = T.thread_id([256])
    B[bx * 256 + tx] = A[bx * 256 + tx] * T.float32(2.0)
```

`T.device_entry()` 用于标记进入 GPU 代码的入口。`LowerTIRx` 依据该标记建立对应的线程绑定；随后的 `SplitHostDevice` Pass 会将由此形成的设备端区域提取为一个独立的 Kernel。`T.cta_id([4])` 指定沿 x 维度启动 4 个 CTA，`T.thread_id([256])` 指定每个 CTA 包含 256 个线程。在这个阶段，`bx` 和 `tx` 仍然是抽象的 TIRx 标识符。

**2. `LowerTIRx` 将抽象标识符降级为 TIR 线程绑定。** 它将 `bx` 绑定到 `blockIdx.x`，并将 `tx` 绑定到 `threadIdx.x`。省略缓冲区声明后，其核心计算等价于：

```python
with T.launch_thread("blockIdx.x", 4) as bx:
    tx = T.launch_thread("threadIdx.x", 256)
    B[bx * 256 + tx] = A[bx * 256 + tx] * T.float32(2.0)
```

这仍然是 TIR，而不是 CUDA 源码。上面的代码片段仅保留了关键的映射关系；下一节将演示如何打印完整的编译器输出。

**3. 后续 Pass 拆分 Host/Device 代码并生成 CUDA。** 编译器最初接收的是单个 TIRx 函数。在 `LowerTIRx` 建立线程绑定与设备端区域后，`SplitHostDevice` 会生成两个 TIR 函数（`PrimFunc`）：

```text
host launcher (generated from scale)
  `-- launch scale_kernel with gridDim.x = 4 and blockDim.x = 256

device scale_kernel
  `-- each GPU thread multiplies one input element by 2
```

宿主机函数保留 Kernel 启动逻辑，而设备端函数保留逐元素计算逻辑。随后，`MakePackedAPI` 将宿主机函数适配为 TVM 运行时使用的统一调用约定。设备端函数则进入 CUDA 后端，最终生成等价于如下形式的 CUDA 代码：

```cuda
__global__ void scale_kernel(float* A, float* B) {
    int i = blockIdx.x * 256 + threadIdx.x;
    B[i] = A[i] * 2.0f;
}
```

简言之，TIRx 负责描述线程组织与计算逻辑，`LowerTIRx` 将抽象标识符转化为 TIR 线程绑定，`SplitHostDevice` 将 CPU 端启动逻辑与 GPU 端计算分离，最终由 CUDA 后端发射出 CUDA 源码。

此处无需边界检查，因为 `4 * 256` 恰好等于 1,024。对于任意一般长度 `N`，应当使用向上取整除法确定 CTA 数量，并在 Kernel 主体中用 `i < N` 进行边界保护。

### 检查中间 IR 与生成的代码

要检查中间阶段的 IR，只需运行前几个 Pass 并在管线其余部分之前停下即可。下面的代码先将 `scale` 以全局名称 `main` 放入一个 `IRModule` 中。CUDA 目标选择了 GPU 后端，而 `with_host("llvm")` 则为 CPU 端启动器选择了 LLVM 后端。`BindTarget` 将这两项选择附加到模块上，随后我们仅运行 `LowerTIRx`：

```python
from tvm.tirx import transform as TT

target = tvm.target.Target("cuda").with_host("llvm")
mod = tvm.IRModule({"main": scale})
mod = TT.BindTarget(target)(mod)
mod = TT.LowerTIRx()(mod)         # run LowerTIRx to lower abstract thread IDs
print(mod.script())               # inspect the IR after LowerTIRx
```

输出结果中应当包含针对 `blockIdx.x` 与 `threadIdx.x` 的线程绑定，而原先的 `T.cta_id` 与 `T.thread_id` 调用则应已消失。

要检查最终生成的 CUDA 代码，只需运行完整的编译管线即可。在本示例中，宿主机模块恰好导入了一个设备端模块，因此 `imports[0]` 就是生成的 CUDA 模块，调用 `inspect_source()` 即可返回其源码：

```python
exe = tvm.compile(tvm.IRModule({"main": scale}), target=target, tir_pipeline="tirx")
cuda_mod = exe.mod.imports[0]
print(cuda_mod.inspect_source())
```

生成的代码中应当包含 `blockIdx.x`、`threadIdx.x`，以及将每个输入元素乘以 2 的逐元素乘法操作。
