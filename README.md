# Embuddies Engine

[Native MJCF import and capture](docs/mjcf.md) · [Gantry example](examples/gantry.xml)

## Windows 单文件版

双击 `Embuddies.exe` 即可启动。内置的 Rust 仿真与渲染服务只监听本机随机端口，界面由系统浏览器打开。关闭启动窗口或按 Ctrl+C 结束服务。关闭网页不会自动关闭进程。默认使用 CPU，无需安装 Python、Rust 工具链、Blender、MuJoCo、Isaac Lab 或 CUDA Toolkit。

- 使用“内置场景”切换双轴检测台、平行夹爪、三关节机械臂和线性滑台。设置目标后点击“应用目标并复位”，再播放或单步执行。
- “打开场景 / URDF”读取 16 MB 以内的 Engine JSON。也可同时选中一个固定基座 URDF（最多 1 MiB）及引用的 OBJ、二进制 STL 文件（上传合计最多 8 MiB，展开后有场景大小限制）。网格文件名须唯一，避免绝对路径、上级目录和 package://。仅处理选中的文件。导入后自动取景，双击场景树中的物体聚焦，点击“全景”查看全部。切换场景可以撤销。使用“导出场景”保存修改。不会自动覆盖源文件。该入口不导入 .blend 或 MJCF。
- `Embuddies.exe desktop --cuda auto --open` 尝试 GPU 相机。额外指定 `--cuda-physics 0` 请求 GPU 物理求解，需兼容的 NVIDIA 驱动。无参数启动不加载 GPU 驱动。
- `Embuddies.exe --help` 列出独立程序支持的命令。未知命令直接报错。需要 Python 扩展的研究功能可用 `python -m embuddies` 单独启动。

Linux x86-64 便携包解压后执行 `./emb desktop --port 0`，使用输出的本机地址。远程机器可通过 SSH 转发该端口。源码构建可运行 `EMB_CUDA_BUILD=1 cargo build --locked --release -p emb-cli`，仅分发 `target/release/emb`。

开发者可从仓库根目录用 PowerShell 运行 `./scripts/build-portable.ps1`，在 Windows x64 MSVC 目标上静态链接 C 运行库。可用 `-Cuda` 加入 GPU 内核。运行 `python scripts/audit_desktop.py <EXE路径>` 在空目录和空 PATH 下核对内置场景。构建工具和测试工具均无需分发。

[多轴关节、闭链约束与 MuJoCo 对照](docs/constraints.md) · 四连杆演示可在 Studio 导入 `examples/fourbar.json`。演示中的杆件外观用于标示连接关系，质量与碰撞由各关节处的实体块定义。

## 默认发行版的边界

单独构建 `cargo build --locked --release -p emb-cli`。默认桌面和命令行只提供场景编辑、几何、物理、相机采集、并行步进与回放。训练面板、训练 API、模仿学习、PPO 及其 GPU 更新内核不随默认包分发。保留伺服目标和外部动作文件，策略可在引擎外计算。MuJoCo 对照构建独立安装。构建发行包时避免同时选择工作区中启用研究功能的其他包，Cargo 会合并共享依赖的功能。

| 目的 | 默认入口 |
|---|---|
| 打开编辑器 | 双击 Windows 程序，或 `emb desktop --open` |
| 读取机器人 | 在「打开场景 / URDF」中一并选中机器人描述和网格 |
| 验证单个动作序列 | `emb simulate examples/linear.json examples/linear-actions.json --stride 10` |
| 可视化回放 | `emb studio examples/transfer.json --actions examples/transfer-actions.json --stride 20 --open` |
| 多世界仿真和数据 | `emb batch`、`emb capture` |
| 资产与编辑操作 | `emb mesh`、`emb mass`、`emb edit`、`emb urdf`、`emb urdf-normalize` |

### 同步缩放

选中没有父子关系的固定物体或自由刚体，在「刚体属性」中填写相对倍率。以刚体坐标原点为中心，统一缩放所有外观、碰撞体和局部偏移。勾选「保持碰撞底面高度」会按初态碰撞包围盒最低点修正物体的世界 Z 坐标。未勾选时保持刚体原点。缩放锁定显式惯量和关节层级。下方单个几何的编辑仍然独立，适合需要简化碰撞代理的资产。

编辑事务示例：

```json
{"ops":[{"op":"scale_body","body":"payload","factor":1.25,"keep_bottom":true}]}
```

Studio 的「场景编辑指令」只粘贴 `ops` 数组。尺寸倍率为 k 且密度固定时，质量乘以 k³，质心局部坐标乘以 k，绕质心惯量乘以 k⁵。静态物体显示几何估算质量，不参与动态求解。将鼠标停留在质量行可查看惯量矩阵。无效尺度或初态穿透超过编辑阈值会使整个事务回滚。

### 研究扩展的兼容构建

下文中涉及 `episodes`、`imitate`、`ppo`、`assess`、`rollout`、`--policy`、`--imitation` 或训练面板的操作仅适用于 `research`。使用单独的目标目录保存扩展版本，避免覆盖引擎。研究功能目前按编译选项隔离，无法在运行中动态装卸。

```sh
cargo build --locked --release -p emb-cli --features research --target-dir target-research
```

**回归检查**　默认程序运行 `python scripts/audit_core.py <EXE路径>` 和 `python scripts/audit_desktop.py <EXE路径>`。GPU 构建另运行 `python scripts/audit_cuda_physics.py <EXE路径> --core`。扩展程序运行 `python scripts/audit_lab.py <EXE路径>` 等研究回归。

### Studio 并行训练（仅研究扩展）

双击后在左侧展开「并行训练 · PPO」。选择 CPU 或 CUDA、并行世界数（2–64）、更新轮数（1–500）和种子，点击「开始训练」。CUDA 训练需要带内核的构建和兼容的 NVIDIA 驱动。默认 CPU 训练可在没有 GPU 的电脑上运行。

- 训练使用点击时场景的初态，要求有 1–12 个可驱动关节、有效目标和通过初始穿透检查的场景。每个并行世界采样经过几何筛查的目标。关节面板输入的目标用于回放。以此训练的是残差位置跟踪控制器，抓取、装配等任务成功率需另外评测。
- 训练线程独立于编辑器。可以继续编辑或播放，不能重复启动训练。停止请求在更新边界生效，保留上次已完成的策略。关闭程序前请导出需要保留的策略及场景，训练不会自动写盘。
- 面板对比初始策略和最后一次更新后的策略。达标数统计末 5 个控制步连续通过所有关节判据的世界数。MAE 是末态关节位置在归一化坐标上的平均绝对误差，越低越好。普通和扰动评估使用同一批目标。训练不会自动切换控制器。
- 点击「使用策略并复位」再播放。切回伺服可恢复默认控制。跨场景复用会检查关节名称与顺序、限位、步长、控制间隔和策略维度，不保证不同机构的动力学一致。
- 「导出策略」下载一个包含参数、校验值和报告的 JSON。下次打开匹配的场景，使用训练面板里的「导入策略」。场景文件和策略文件分别导入。终端版 PPO 的双文件检查点另有格式。
- 开发验证可运行 `python scripts/audit_lab.py <EXE路径>`，追加 `--cuda` 检查 GPU 训练。详见[桌面训练复测](docs/desktop-training.md)。


## 选择物理后端

| 入口 | 实际执行 | 依赖 |
| --- | --- | --- |
| `World.load("scene.json", backend="rust")` | Engine 场景、刚体与关节步进、快照和分支 | 默认原生包，CPU 无需安装其他仿真器 |
| `emb batch / studio / ppo --cuda-physics 0` | Rust 原生接触求解，PPO 支持 GPU 更新 | CUDA 版独立程序与 NVIDIA 驱动 |
| `train --cuda-physics --contacts` | Rust NVPTX 批量接触与关节求解 | 支持 CUDA 的构建、驱动和 Python 训练环境 |
| `World.load("world.xml")` | MJCF 由 MuJoCo 求解，Rust 调用其动态库 | 单独安装 reference 构建和 MuJoCo 3.3.1 |
| `warp_batch.py --lab` | MuJoCo Warp 步进，Isaac Lab 管理任务 | 独立对照环境 |

省略后端时，Engine JSON 和 .urdf 默认使用 Rust，MJCF 默认使用 MuJoCo。只装原生包不能直接运行 MJCF。Blender 用于可选的外部资产编辑与回写。Studio、训练和数据工具仍含 Python 与前端代码。

参考[原生安装说明](docs/native.md)。运行 `cargo native-test` 可排除 MuJoCo 桥接库。安装原生 wheel 后，在源码树外用 Python 运行仓库的 `scripts/verify_native.py`，它会屏蔽 MuJoCo 导入并检查扩展的编译功能。

Native contact accepts an optional scene field
`"contact_response":{"time_constant":0.02,"damping_ratio":1.0}`.
Time is in seconds (at least two simulation steps), ratio >= 0.5.
This mass-normalized normal law uses a 1 mm impedance transition and an
approximate friction-pyramid regularizer. It permits significant overlap at
speed. Check penetration against feature thickness before using for grasps.
The default remains rigid. Fixed stiffness/damping remain available.
Run `python scripts/compare_response.py response.json` with CUDA and MuJoCo
to compare vertical trajectories, including compound contacts. This check
does not establish lateral, joint-force, or real-hardware accuracy.


[Rust 材质相机](docs/camera.md) · 机械臂外观网格、并行 RGB-D、分割和 HDF5 采集。

[Rust 资产管线](docs/assets.md) · 导入 OBJ / STL、按需获取远程资产、生成碰撞几何和导出选中零件。

[Standalone Rust build, world API and RGB-D recording](docs/native.md)

[打开 Engine Studio 使用指南](STUDIO.md) · 自然语言创建、导入、编辑、RUA 回放、PPO 与行为克隆。

新功能见 [机器人训练与实拍数据工作流](ROBOTICS.md) 和 [L40S 验证报告](VALIDATION.md)。
用于具身研究的环境编译、编辑、仿真和轨迹采集工具。输入是带稳定 ID 的零件和关节描述，输出是可编辑场景、可执行 MJCF、批量评测和控制步对齐的 HDF5 数据。

## 独立程序的 GPU 物理与训练

```sh
EMB_CUDA_BUILD=1 cargo build -r --locked -p emb-cli --features research
emb batch examples/transfer.json examples/transfer-actions.json --worlds 8 --stride 20 --cuda-physics 0 > states.jsonl
emb studio examples/transfer.json --actions examples/transfer-actions.json --stride 20 --cuda-physics 0 --cuda auto --open
emb ppo examples/linear.json examples/linear.json new-run --worlds 32 --updates 240 --seed 7 --cuda-physics 0
emb episodes examples/linear.json new-eval --episodes 128 --seed 5792 --workers 4 --policy new-run
python scripts/audit_cuda_physics.py target/release/emb
```

Windows PowerShell 编译前设置 `$env:EMB_CUDA_BUILD='1'`。使用已有 CUDA 版 emb 时无需 Rust、Python 或其他仿真引擎。上面的 Python 仅用于自动比对。相机选项 `--cuda` 与求解器选项 `--cuda-physics` 相互独立。物理默认使用 CPU，指定 CUDA 设备失败时直接报错。

- `batch` 按种子（默认 7）和世界编号采样场景 variations。支持 1 至 4096 个世界，控制间隔 1 至 512 步。输入可为 [帧][关节] 共享控制或 [帧][世界][关节] 独立控制。首行输出场景布局、采样尝试编号和后端，随后输出初态和每个控制边界的坐标、速度及末步接触冲量。CPU 逐世界执行作为核对基准。CUDA 同批要求步长、关节数、碰撞记录宽度一致。完整状态读回和 JSON 序列化有开销。
- Studio 单世界回放逐物理步累加部件冲量供模仿策略使用。倒带重放历史，编辑后重建求解器。界面指标栏显示物理后端，右下角按钮只切换相机。
- `ppo` 使用 Rust 实现的关节目标跟踪课程。GPU 路径在设备端执行接触步进、策略采样、优势估计和 Adam 更新。主机编排课程、评测与导出，策略文件可在 CPU 回放。CPU 训练改用 `--workers 4`，不能与 GPU 选项同时指定。
- Windows RTX 4070 Laptop 单次实测，linear 单关节、种子 7、32 个世界、240 轮，含启动与评测的总耗时 CPU 四线程 12.97 秒，GPU 70.39 秒。两端 held5 均从 5/32 升至 32/32，训练后平均绝对误差分别为 0.005946 和 0.005966。两份策略在 CPU 上另用种子 5792 测试固定目标，均 128/128 达到终止条件。该小任务不能代表抓取成功率或大批量吞吐。

### 高速接触回归与训练计时

三关节搬运场景在随机控制下可能产生高速自旋。线性扫掠的候选接触有时会落在旋转后的物体外部。内核只在预测物体对真正交换法向冲量后扣除撞击次数。对重复候选，支持自由刚体和纯平移链的短距离姿态试探。按较薄碰撞体特征尺寸的 1/64 限制试探距离，端点重叠时二分逼近接触边界。其他物体和关节限位仍可截短该步。每个物理步仍有 16 次撞击和独立的运动细分上限。转动关节链仍使用已有角运动分段。极短的擦碰可能落在采样间隙中，未提供任意运动的连续碰撞保证。

```sh
cargo test --locked -p emb-world --no-default-features --test rotating_contact
python scripts/audit_cuda_physics.py target/release/emb
emb ppo examples/transfer.json examples/transfer.json new-cpu --seed 7 --worlds 32 --updates 240 --workers 4
emb ppo examples/transfer.json examples/transfer.json new-gpu --seed 7 --worlds 32 --updates 240 --cuda-physics 0
```

- `engine/crates/emb-world/tests/rotating-contact.json` 保存三段在 acac3ad 上失败的动作。每个目标保持 10 步，共 400 个物理步。Rust 测试比较整段和逐步推进，检查四元数归一化及冲量有限性。CUDA 审计逐步比较两端的位置、速度、接触对和冲量。
- `report.json` 中的 `timing_s` 为各阶段主机计时（秒）。module 为 CUDA 模块加载，baseline 和 evaluation 为训练前后评测，setup 为训练环境和优化器准备，rounds 包括采样、更新、课程调度和逐轮记录，checkpoint 包括策略编码及释放训练池。进程初始化、解析输入和最终文件持久化不计在内。评测与训练共享同一已编译模块，各自独立分配世界状态和工作区。
- 该训练使用随机关节目标，held5 表示最后五次观察均达到跟踪要求的世界数。请另用任务级判据评估抓取、保持和放置。比较速度时应固定硬件、场景、种子、世界数和轮数，单独记录首次运行和缓存已热的结果，避免其他 GPU 作业同时运行。

- CUDA 接触求解按世界数调整每块线程数，关节专用内核保持原有布局。在 Windows RTX 4070 Laptop 上用上面的 transfer 配置改为 8 轮，固定 64 线程与自适应两版交替按 A/B/B/A 运行。相同接触修复、热缓存下，进程总耗时分别为 14.78、8.02、8.08、14.30 秒，四次策略 SHA-256 相同。此处只比较两种 GPU 调度，未验证其他显卡上的收益。

### 在 Studio 中运行关节跟踪策略

```sh
emb ppo examples/transfer.json examples/transfer.json residual-run --worlds 32 --updates 240 --workers 4 --seed 7 --goals screened --controller residual
emb assess examples/transfer.json --policy residual-run --worlds 32 --seed 31
emb studio examples/transfer.json --policy residual-run --open
```

- 训练使用 CPU 或将 `--workers 4` 替换为 `--cuda-physics 0`。默认参数仍为 `--goals raw --controller absolute`。控制模式和目标采样可以分别切换。报告中 training_goals、evaluation_goals 标明所用分布，screen 记录训练重采样次数。
- `screened` 固定初始自由物体，沿初始关节位置到候选目标的直线检查 32 个离散位姿。若最大穿透比初态多 1e-8 米以上，按随机种子、轮次、世界编号和课程难度重新采样整组关节。每个世界限 128 次，失败会报告错误。筛查不能保证连续路径或动态可达性，也可能排除需要主动推开障碍物的任务。仅用于关节跟踪。
- `residual` 把目标作为初始位置指令，网络在目标上叠加最多关节全行程的 10% 作为修正。输出层零初始化。增益和偏置扰动在合成指令后作用。保留原 PPO 的潜变量概率和误差判据。新策略文件头 EMBRSD01，绝对控制仍用 EMBPPO01。运行前校验策略散列、关节顺序、限位、步长与控制间隔。
- `assess` 可以重复指定 `--policy DIR`。所有策略与直接位置控制均在独立 CPU 世界上比较。分别输出原始和筛查后目标、对应的常规和扰动结果。held5 要求所有关节连续五次的归一化绝对误差小于 0.1。失败轮次列在 failures 中，计入总世界数，均值只基于 completed。精度指标是归一化关节误差，不代表末端空间距离或抓取成功率。
- Studio 从场景 task.goal 读取目标，每 10 个物理步根据最新关节状态计算动作，显示当前值、目标及最大关节误差。修改目标后点击“应用目标并重置策略”，可撤销或导出。支持 `--cuda-physics 0`，策略推理在 CPU。与动作回放和模仿模式互斥。
- 运行 `python scripts/audit_tracking.py target/release/emb` 测试训练、重载、目标编辑、撤销和错误处理，附加 `--cuda` 检查设备训练与回放。详见[跟踪实验记录](docs/tracking-evaluation.md)。

## 原生 Studio

```sh
emb studio examples/transfer.json --actions examples/transfer-actions.json --stride 20 --open
emb studio examples/transfer.json --imitation skill --open
emb studio examples/linear.json --port 8121
```

每次启动一个实例。首条命令使用动作文件，第二条需要 research 构建和下节训练的策略目录，第三条进入手动关节控制。仅需原生 emb 可执行文件、Engine JSON 和浏览器。页面随 Rust 二进制分发，无需 Python、Node、Blender、MuJoCo 或外部静态资源。默认使用 CPU 并行渲染，CUDA 构建可启用 GPU 相机。模型对话和训练作业入口仍在 Python Studio 中。

- 默认只监听 127.0.0.1:8121。使用 `--port 0` 自动选择空闲端口，终端打印实际地址。关闭浏览器不会结束服务，在终端按 Ctrl+C 停止。只用于可信本机环境，不提供多用户身份验证。服务器使用 SSH 隧道时请保持两端端口相同并访问 127.0.0.1。
- 单击选取，拖动环绕，滚轮缩放。工具栏可切换 XY 平面或单轴移动、5 mm 吸附和碰撞体视图。子节点在属性面板编辑相对位置。支持创建长方体、球体和圆柱体。修改尺寸时先确认选中外观还是碰撞部件，独立外观不会自动改写碰撞模型。
- 编辑指令接收与 `emb edit` 相同的 ops 数组。物理验证、外观编译和控制器绑定成功后才生效。修改会回到初态并清空手动轨迹。撤销栈最多 32 份或 64 MiB。选择导出场景写入浏览器下载目录，原始文件保持不变。
- 拖动时间线回退时从初态重新计算。手动控制可从旧时间点提交新动作替换之后的记录。单次请求至多推进 100000 个物理步。时间线至多 100000 个控制周期，播放速度由渲染和仿真共同决定。
- `python scripts/audit_studio_cli.py /path/to/emb` 启动临时本机实例，验证策略轨迹与批量采集一致、回退、相机、拾取、无效指令及撤销。该测试只依赖 Python 标准库。

### CUDA 相机和多世界采集

编译时安装 Rust 的 `nvptx64-nvidia-cuda` 目标，设置环境变量 `EMB_CUDA_BUILD=1` 后运行 `cargo build --locked --release -p emb-cli`。省略该变量的构建仍支持 CPU。运行 CUDA 版需要兼容的 NVIDIA 驱动。Rust PTX 直接嵌入可执行文件，使用驱动 API，不需要 Python、CUDA Toolkit 或其他仿真器。

```sh
emb studio examples/transfer.json --actions examples/transfer-actions.json --stride 20 --cuda auto --open
emb simulate examples/transfer.json examples/transfer-actions.json --stride 20 --frames take --visual --studio --cuda 0
emb episodes examples/transfer.json dataset --episodes 8 --workers 4 --actions examples/transfer-actions.json --stride 20 --frames --visual --studio --cuda 0
```

- Studio 的 `--cuda auto` 尝试设备 0，初始化失败会打印原因并使用 CPU。显式编号要求设备可用。可在右下角切换 CPU 与 CUDA。拾取保留 CPU 单射线。仅指定相机选项时物理步进仍在 CPU 完成。
- Rust 库 `emb-cuda` 管理驱动上下文、相机、缓冲区和视觉几何缓存。普通视口只回传 RGB，精细光影需要额外通道消除边缘噪声。GPU 对象按进程复用，场景编辑后重新上传变化的几何。
- 离线采集要求 `--frames`。每个世界按物理推进顺序编码相机姿态，每批最多 16 帧，遇到尺寸、布局变化或容量限制提前提交。结束时写出尾批。多个采集线程共享一个 CUDA 相机，GPU 提交串行，批内按像素并行。camera.json 记录设备名称和提交批数。恢复采集时检查相机设备和二进制，避免混用不同配置。
- `python scripts/audit_cuda_studio.py /path/to/emb --device 0 --repeat 5 --out NEW.json` 需要 NumPy。它比较同一视角的 CPU 和 CUDA，检查场景修改与撤销后的缓存，核对逐帧深度、法线、编号、颜色、状态及恢复行为。帧耗时包含本机 HTTP 往返与读回，不含浏览器绘制或设备初始化。

## Rust 原生模仿学习

```sh
emb episodes examples/transfer.json demos --episodes 16 --workers 4 --seed 73 --actions examples/transfer-actions.json --stride 20 --servo examples/transfer-servo.json
emb imitate demos skill --sensor left left_shape --sensor right right_shape
emb episodes examples/transfer.json eval --episodes 8 --workers 4 --seed 8071 --imitation skill --frames --visual --studio
```

上述命令使用 CPU 和原生可执行文件。固定场景仅用于接口检查。要验证物理参数变化，请使用带 variations 的场景族，或运行下方审计。推理只需策略目录和新场景。

- 训练读取已完成的原生轨迹目录。每批至少两轮，允许重复指定 `--add OTHER_RUN` 合并不同采集批次。批次之间要求关节顺序、父节点、关节类型及轴、时间步、控制步长和序列长度相同，传感器按物体和部件名匹配。训练校验清单、场景和状态哈希。文件校验不能替代可信的数据来源。
- 每个控制阶段独立学习标准化的岭回归反馈律。默认正则项 `--ridge 0.02`。输入为执行前的关节位置、速度、上一步动作以及可选部件上一周期的三轴平均接触力。第一个周期缺失的动作和力填零。不读取自由物体真值、专家内部状态或未来观测。输出裁剪到该阶段各关节的示范范围，仍受引擎关节限位约束。
- policy.json 和 report.json 用于推理，mean.json 是逐步平均动作基线。未筛除失败示范。固定时长、阶段对齐是当前假设，不支持不同长度轨迹的自动对齐或视觉策略。所有示范特征和拟合参数放在内存中。HDF5 导出保留实际动作并标记 planner=imitation，不推断成功标签。
- `python scripts/audit_imitation.py /path/to/emb NEW_DIR` 训练并对照平均动作、关节反馈、触觉反馈和专家反馈，比较等量多批示范。相同场景族使用未参与训练的种子，另测更重且低摩擦的条件。种子 134981 用于最后一次留出对照。判据见多世界采集章节，不能据此推断真机成功。
- 在安装原生 wheel 和 MuJoCo 3.3.1 的环境运行 `python scripts/reference_feedback.py NEW_DIR --imitation`，用实发动作对比两种原生接触设置与参考垂直轨迹。

## 原生接触反馈控制

```sh
emb episodes examples/transfer.json capture --episodes 1 --actions examples/transfer-actions.json --stride 20 --servo examples/transfer-servo.json
```

每个控制通道绑定一个位置关节 joint 和一个检测部件 body/part。reaction 是世界坐标系中的单位反力方向，适用于方向固定的夹具。direction 为关节闭合方向（±1）。首步直接执行标称动作。后续当 direction × (标称目标 − threshold) ≥ 0 时，控制器读取上一周期部件总接触冲量除以周期时长，分解法向及切向力。没有使用物体位姿、密度或摩擦系数。部件可能接触多个物体，合力不区分接触对象。

- 目标力取 preload + ratio × 切向力与 ceiling 的较小值（N）。ceiling 限制请求值，不能保证真实接触峰值。切向力是负载线索，并非直接测得的滑移速度。
- 每周期位置修正增量为 gain × (目标力 − 法向力)，增量受 rate × 周期时长限制，累计幅度限制为 travel。增益以关节单位/N 表示，改变控制频率需重新验证。解除控制时立即清零修正。超出物理关节范围的动作会被拒绝。
- HDF5 中 actions 为实发动作，nominal_actions 为原轨迹，feedback 按配置顺序记录每个通道的法向力、切向力、请求力和位置修正量。配置参与续跑校验。
- `python scripts/audit_feedback.py /path/to/emb NEW_DIR --seed 8071` 比较固定、固定中档、固定高档和在线反馈。加 `--pyramid` 在另一新目录使用金字塔接触模型。不同配置分别重新执行闭环。夹持检查沿用下节判据，平均法向力为前 40 个控制区间双侧绝对轴向冲量除以时长的均值。
- 在安装原生 wheel 和 MuJoCo 3.3.1 的环境中，`python scripts/reference_feedback.py NEW_DIR` 用同一实发序列对照 MuJoCo 和 Rust 金字塔模型。只比较连续抬高和垂直轨迹，不把回放当作独立闭环。金字塔配置同时改变摩擦混合和接触响应，不能由此分离出单个因素的贡献。

## Rust 多世界采集与恢复

原生 CPU 命令可直接运行，不启动 Python、Blender、Isaac Lab 或 MuJoCo。旧的 `generate` 和 `collect` 仍可用。

```sh
emb episodes examples/linear.json runs --episodes 8 --workers 4 --seed 73 --shooting --frames
emb episodes examples/linear.json runs --episodes 8 --workers 2 --seed 73 --shooting --frames --resume
emb episodes examples/transfer.json transfer-set --actions examples/transfer-actions.json --stride 20 --frames --visual --studio --episodes 1
python -m embuddies pack runs runs.h5
```

- 位置任务可选候选动作搜索 `--shooting`、原生 PPO 检查点目录 `--policy RUN` 或默认目标跟踪。策略按 10 个物理步控制一次。固定动作 `--actions` 只记录回放，不推断任务成功。
- 场景族可按 body 和 visual 名称随机化 rgba、pos、scale。视觉变化不会修改碰撞体。每轮保留初态、每步动作后状态、瞬时力和区间冲量。启用相机后，N 个动作对应 N+1 组 RGB、深度、法线和部件编号。
- 每次使用新目录。中断后保持同一二进制、输入内容、种子和配置，可更改线程数（1–64）。只允许单进程写同一目录。逐轮校验已发布文件，损坏即报错。未发布的临时目录不计入结果。结束后检查 complete.json。
- 打包需安装同版本 Python 包、h5py 和 numpy，在源码目录外运行。新文件采用 embuddies.transitions.v1 或 embuddies.replays.v1，转换时逐轮校验哈希。
- 在已安装原生包的环境依次运行 `python scripts/audit_episodes.py /path/to/emb NEW_DIR` 与 `python scripts/study_episodes.py /path/to/emb NEW_DIR`。前者中断自己的采集子进程并测试恢复，后者比较相同 32 个训练世界、8 和 240 次更新的线性跟踪策略，并在 128 个密度及摩擦变化的世界检查固定抓取动作。抓取判据仅为释放前连续 5 个采样点抬升超过 70 mm，每个区间左右夹垫都有接触且无桌面接触。它不验证完整搬运或真机成功。

## 自由刚体外观、抓取和训练数据

```sh
emb simulate examples/transfer.json examples/transfer-actions.json --stride 20 --visual --studio --frames transfer
python scripts/audit_free_visual.py /path/to/emb new-audit --cuda --reference
```

第一条命令完全由 Rust 执行。从已安装的原生 wheel 运行第二条命令。可省略 --cuda 和 --reference 进行 CPU 验证。--reference 单独使用 MuJoCo 3.3.1。若有本地 Panda XML 与配套网格，可再加 --panda /path/to/panda.xml 和 --cuda，验证深度引导与双指反馈控制。

- free 刚体的 visuals 以其局部原点为基准，随位置和 wxyz 四元数变换。碰撞体偏心或有多个零件时仍以刚体为准。场景中自由体的顺序与 qpos 的七元数据块对应，不能拿碰撞标签当索引。
- edit 支持 add_visual（body 和带 id、kind、rgba 的 value）、remove_visual（body、part）、visual_geometry（body、part 和完整几何 value）。visual 可写入 replaces 数组。替换几何保留位置和材质。所有操作与其他场景编辑一起验证并提交。
- attach_visuals 可挂载自由物体的 OBJ/STL，替换上次外部挂载并保留其他刚体的内嵌外观。禁止同时给同一刚体指定内嵌和外部外观。接触数据按碰撞标签保存，视觉分割按相机标签保存。
- 示例的夹爪外壳和标记仅用于观察，实际参与求解的是简化碰撞体。20 ms 采集一次动作后图像与瞬时力，part_impulse 覆盖全部 20 个子步。每组执行 60 次控制，含松爪落回台面的过程。零摩擦组将所有接触面的摩擦置零，参考仿真使用 condim=1 消除切向约束。
- report.json 中 full_rate 逐毫秒比较物体竖直位移，default 和 pyramid 分别表示默认接触和 20 ms 时间常数、阻尼比 1 的金字塔摩擦锥。结果只适用于这条轨迹和当前配置。八世界验证与 Panda 实验为独立测试。

## 分离机器人外观与物理几何

```sh
emb urdf examples/inspection-visual.urdf robot.json
emb edit robot.json examples/appearance.json painted.json
# commands.json 示例为 [[0.2,0.02],[0.3,0.04]]
emb simulate painted.json commands.json --stride 20 --frames camera --visual --studio
emb simulate painted.json commands.json --stride 20 --frames collision
```

Rust 把每个 link 的 visual 转成所属刚体的 visuals。replaces 指定仅在视觉模式隐藏的碰撞零件。焊接到同一刚体的其他零件若缺少视觉模型，仍显示原几何。支持基础形状、相对路径 OBJ/STL 开放网格和命名或内联 RGBA 颜色。渲染使用不透明 RGB，暂不加载纹理或 DAE。仅需物理时用 emb urdf INPUT OUTPUT --collision-only 跳过外观和外部视觉文件。

在 Studio 导入 robot.json 后，选择树中的“外观”条目即可改位置、缩放、颜色和表面材质。批量修改使用 visual 操作，参见 examples/appearance.json。外观不会重算刚体惯量。--visual 控制几何，--studio 启用材质和阴影。视觉模式下 part.u16 的索引对应 camera.json 的 camera_labels，背景为 0。力和冲量始终使用 states.jsonl 的碰撞零件顺序。

```python
from embuddies import World
from embuddies.record import record

world = World.load("painted.json")
try:
    rgb = world.render(visual=True, shading="studio")["rgb"]
    collision_ids = world.render(visual=False)["part_id"]
finally:
    world.close()
record("painted.json", [[0.2, 0.02], [0.3, 0.04]], "episode.h5", stride=20)
```

record 默认采用已嵌入的外观，visual=False 可显式采集碰撞视图。自包含外观使用 embuddies.native.v3，网格和材质存入 scene_json。读取 part_id 使用 camera_labels，接触力使用 labels。相机帧对应执行后的状态，CLI 另含初始帧。scripts/audit_urdf_visual.py EMB 新目录 [--cuda] 检查两种输出的时序、像素和物理量。CUDA 允许 RGB 量化差异最多 1 级，深度、分割与法线逐值核对。

## 从 URDF 到原生世界

```sh
emb urdf examples/inspection.urdf inspection.json
emb ppo inspection.json inspection.json run-inspection --worlds 32 --workers 4 --updates 240
emb urdf-normalize examples/inspection.urdf examples/inspection-link-frame.urdf
```

```python
from embuddies import World

world = World.load("examples/inspection.urdf")
try:
    print(world.joints)
    snap = world.snapshot()
    plans = [[[.08 * (i - 4), .01 * i]] * 100 for i in range(8)]
    print(world.branch(snap, count=8).rollout(plans, steps=100))
finally:
    world.close()
```

原生 CLI 和 Python 的 arm_import.import_arm 及 World.load 共用 Rust 导入器。输入应为可信的固定基座机器人，根节点固定，至少一个有界 revolute 或 prismatic 关节。关节按文档深度优先排列，世界用活动连杆名寻址。JSON 的 urdf.joints 保存对应原关节名，urdf.owners 映射焊接后的所属刚体。固定零件的位姿、质心和惯量合并到所属刚体。

- 碰撞体支持 box、sphere、cylinder、目录内相对路径 OBJ/STL。支持单独的外观层，暂不加载 ROS 包、传感器或 transmission。缺少显式惯量的活动零件按碰撞体和 600 kg/m³ 估算，多个形状按质量相加。无碰撞、无惯量的固定空坐标架不贡献质量。
- 关节 effort 为力或力矩上限，velocity 仅保存为元数据。引擎设置默认位置驱动，转动 kp/kd 为 10/0.5，移动为 100/2。初始位置取限位内离零最近的值。训练前按硬件校准。暂不支持 continuous、mimic、多自由度和非零干摩擦。
- urdf-normalize 将旋转惯性坐标系的惯量改写为连杆系完整张量，保留质心和其他 XML。用新文件名，建议与原文件同目录以保留相对网格路径。MuJoCo 3.3.1 直接读取示例原文件时与解析惯量有差异。scripts/audit_urdf.py 接受 emb 二进制路径，分别报告直接读取、解析惯量校准和规范化文件的 500 步无接触对照，后两项要求最大误差小于 1e-8。此测试不验证接触求解或电机真实性。

## 独立 Rust 并行训练与回放

使用 native 构建的 emb，按顺序运行。输出路径须为新路径。

```sh
emb edit examples/linear.json examples/workcell-edit.json edited.json
emb ppo examples/linear.json edited.json training --worlds 32 --workers 4 --updates 240 --seed 7
emb rollout edited.json training actions.json --steps 32
emb simulate edited.json actions.json --stride 10 --frames replay
```

独立 CLI 用 emb-dynamics 接触世界、Rust PPO 和 Adam 在 CPU 训练关节跟踪，无需 Python、MuJoCo 或 CUDA。用 --also other.json 增加训练场景，各组共享策略，独立调节课程难度。模型的关节顺序、限位与步长需一致。每轮每世界 32 个控制周期，每周期 10 个物理步。rollout 按场景 task.goal 在线计算动作，读取策略时核对 SHA-256 与控制契约。simulate 重放导出的动作，不再运行策略。

rounds.jsonl 是逐轮进度，不能用于断点训练。训练完成后保留 policy.emb 和 report.json。before / after 比较同一批目标，stress 字段另测执行器扰动。held5 统计最后连续 5 个周期所有关节归一化误差均小于 0.1 的世界数，不考核末速度或抓取成功。独立评测的目标采样与 Python 评测不同。安装 native wheel 后可运行 python scripts/audit_ppo_cli.py /path/to/emb 核对相同训练配置的策略字节和 Studio 回放，不能据此推断与 MuJoCo 的物理等价性。

Studio 进程可设置 EMB_NATIVE_CLI 为 emb 可执行文件绝对路径，在原生接触、课程训练和 rust_ppo 同时选中时使用该入口。其余训练路径保持不变。

## Rust 场景批量编辑

```bash
emb edit examples/linear.json examples/workcell-edit.json
emb edit examples/linear.json examples/workcell-edit.json edited.json
emb simulate edited.json examples/linear-actions.json --stride 10 --frames after
```

第一条命令只检查。第二条命令发布到新路径，已有文件不会被覆盖。输出目录需存在且支持硬链接。第三条命令在编辑后的初始状态重新仿真。输入场景和旧回放不变。

Python 入口为 `from embuddies.scene import edit_native`，调用 `candidate, report = edit_native(scene, request)`。Python Studio 的「属性 → 场景批量编辑」可以粘贴请求并先检查再提交。对应接口为 `POST /action/edit_preview?key=...` 与 `POST /action/edit_batch?key=...`，沿用 Studio 当前版本 key 及 X-Studio 请求头。预览返回检查报告，提交成功后在新状态的 edit_report 中返回该报告。Studio 额外执行工作台大小限制与场景编译检查。可通过历史版本恢复。

请求为包含 ops 数组的对象。每次最多 128 项，按顺序执行。可填写 base，值为编辑前的规范 JSON 修订号。获取当前编号可提交空 ops 的预览，读取 report.base。变更后使用 report.revision 作为后续请求的 base。max_penetration 是允许的最大初始穿透，单位米，默认 0.002，可调小至 0。检查针对参与求解的碰撞对，不验证任务成功或运动过程的无碰撞性。

| op | 目标与参数 |
|---|---|
| add_body / remove_body | 新增时 value 是完整刚体，删除时传 body ID |
| add_part / remove_part | body 指定所属刚体，新增传 value，删除传 part ID |
| body / part | 用 value 修改位置、四元数等属性。part 还支持密度、摩擦、缩放、颜色和表面处理 |
| geometry | body 和 part 指定零件。value 整体替换局部几何，保留原有位姿与材质 |
| joint / goal | joint 修改已有驱动的参数。goal 的 value 按驱动顺序设置位置目标 |
| place | body 为固定或自由根刚体，anchor 是另一个零件的 ID。side 为 +x、-x、+y、-y、+z 或 -z。gap 是非负间距，offset 为与该轴垂直的三维偏移 |

place 按初始姿态下的世界坐标轴包围盒对齐，使用所选刚体自身所有碰撞零件，不含子节点。非平面和凹形几何即使间距为零也不保证支撑接触。编辑器沿用 Studio 全局唯一 ID 规则。显式惯量锁定的刚体不能更改质量或局部形状。删除节点后若父级、耦合关节、任务目标或随机化声明失效，整批拒绝。编辑只作用于源场景，仿真中的状态不跨版本迁移。

## 独立 Rust 场景编译与采集

```bash
cargo build --locked --release -p emb-cli
target/release/emb simulate examples/linear.json examples/linear-actions.json --stride 10 --frames run-001
```

Windows 可使用同一命令对应的 emb.exe。若设置了 CARGO_TARGET_DIR，请使用该目录内的 release 产物。simulate 通过 emb-world 直接编译内联场景，在 CPU 上步进并使用原生相机。运行此子命令不需要 Python、MuJoCo、Blender 或 Isaac Lab。其他子命令仍可能需要 Python。

- 动作文件是二维 JSON 数组。每行按 joints 顺序给出关节位置目标。自由刚体不占用动作列。stride 为每条动作保持的物理步数，默认 1。首行状态提供顺序和初始穿透深度。后续每行包括命令、时钟、位置、速度和逐零件接触统计。此命令执行已有动作，不生成策略，也不会因目标达到而提前终止。
- 省略 --frames 时仅输出 JSON Lines。指定时必须使用全新目录，父目录需已存在。目录中 states.jsonl 对齐复位帧和每次控制后的图像。camera.json 最后写入，缺失时应视为未完整导出。按帧、行、列、通道排列，分辨率 160×120。rgb.u8 为 RGB，depth.f32 为光轴深度（米），part.u16 从 1 开始索引 parts，0 为背景，normal.f32 为世界系 XYZ 法线。多字节数据使用小端。每帧原始图像约 394 KiB。
- 编译器支持有序的固定平移父级、滑动和转动关节、根级自由刚体、复合惯量和显式惯量、凸包与凸分解、布尔和扫掠几何。最多 512 个碰撞体。外部文件和 MJCF 需要先转换为内联 Engine JSON。相机使用物理几何，不加载外观贴图。Panda 的 XML 导入与动作生成仍需独立准备。
- World.load、ContactWorld 和接触训练模板使用同一 Rust 编译器。旧 compile_contact 保留用于元组导出和数值比较。安装原生 wheel 后从源码目录外运行 `python REPO/scripts/audit_scene.py PATH_TO_EMB --panda PATH_TO_PANDA_XML`，可比对新旧编译的状态与冲量、各传感器输出以及 Panda 夹持回放。不提供 --panda 时跳过机械臂样例。

## 原生场景生成与采集

安装原生 wheel 后，从源码目录外运行。将下方的 REPO 替换为仓库路径。示例中的固定台面、驱动滑台和自由刚体均由 Engine JSON 定义。

```bash
python -m embuddies generate REPO/examples/linear.json line --count 8 --seed 42
python -m embuddies collect line linear.h5 --episodes 8 --seed 17
python REPO/scripts/audit_family.py linear.h5
```

- CLI 的 generate 默认走 Rust。Python 的 generate 在双后端构建中为兼容旧代码默认生成 MJCF，可显式传入 backend="rust"。两种采样器和地面规则不同，同一 seed 不保证产生相同场景。原生场景需要显式台面或地面、至少一个驱动关节以及内联几何。接触检测只拒绝参与碰撞的初始穿透超过 10 微米的样本。
- Rust 使用 seed、世界序号、尝试次数、目标字段和通道决定取值。可随机化刚体或零件的 pos、零件的 scale、density、friction、rgba 和适用的 size、radius、height。不能重复声明一个字段。每个场景保留采样信息。整个批次成功后才发布目录。改动单个场景后，请直接向 collect 传入该场景目录，原批次会检查哈希。
- collect 接受 family.json 所在目录或单个世界目录。单个目录同时有 world.xml 时优先使用参考路径，可传 --backend rust。原生采集按顺序轮转世界，以位置目标为默认策略。成功后难度增加 0.25，失败后降低 0.25，范围为 0 到 1。难度控制摩擦倍率与非耦合驱动初始位置的随机幅度。复位穿透会终止采集。原生输出要求新文件名及支持硬链接的文件系统。
- 每个 data/demo_i 含实际复位后的 scene.json、关节与刚体顺序、T 条动作和 T+1 条状态。contact_force 是最后一个物理子步各刚体所受的合接触力。默认记录 160×120 的 RGB、深度、零件编号、法线及相机参数，可用 --no-render 关闭。audit_family.py 重建每轮环境，逐帧比对状态和图像。
- Rust 负责随机参数、碰撞、物理步进和成像。Python 负责场景装配、策略、课程调度及 HDF5 写入。此采集器按轮串行执行，未使用 GPU 批量训练器。位置跟踪成功不代表抓取成功或真机精度。

## Rust 位置任务与并行试动作

原生 collect 的位置跟踪、动作边界检查、终止判定和下一轮难度计算由 emb-runtime 执行。Python 负责按种子扰动复位参数、传入策略、组织图像和保存 HDF5。MuJoCo 对照采集和 PPO 跟踪奖励不变。

```bash
python -m embuddies collect line shooting.h5 --episodes 8 --seed 17 --shooting
python REPO/scripts/audit_family.py shooting.h5
python REPO/scripts/audit_position.py line position.json
```

- 默认直接提交目标。--shooting 会让 4 个 CPU 工作线程比较 8 条候选轨迹，每条最多向前模拟 8 个控制周期，每次只执行选中的第一个动作。候选首步在当前位置和目标之间插值或外推，增益依次为 1、0、0.25、0.5、0.75、1.25、1.5、2，按关节范围裁剪。后续各步直接跟踪目标。先选预测成功的路径，再按累计奖励从高到低选择，同分优先靠前的候选。训练文件包含 proposal_index、proposal_returns 和 proposal_success。这是基于当前仿真状态的确定性规划，尚无传感器估计或模型不确定性处理。
- 对第 i 个驱动关节，误差为 (q_i - goal_i) / max(abs(goal_i), 1e-6)。奖励为误差向量二范数的负值。默认各维绝对误差不超过 tolerance 时成功。可在 task 中设置 hold_steps 和 velocity_tolerance，例如单滑轨使用 `"hold_steps": 3, "velocity_tolerance": [0.05]`。此时需要连续三个控制周期末都达标，速度上限按关节顺序填写，单位 m/s 或 rad/s。周期内的每个物理子步没有单独检查。达到 horizon 时成功优先，否则记作截断。
- NativeEnvironment.evaluate(paths, workers=4) 接受最多 64 条非空位置指令序列，每条不超过 100000 个物理步。返回顺序与输入相同，包含累计奖励、末步奖励、成功、截断、实际步数和最终驱动关节位置。评估期间释放 GIL，持有当前世界写锁。其他代码推进或恢复世界后，旧任务拒绝继续。结束后请关闭 env.world。
- audit_position.py 用 examples/linear.json 生成的批次配对比较直接跟踪与滚动规划，使用相同种子和预定难度，独立核查奖励和成功条件。分别记录首次进入与稳定保持两种标准。时间只覆盖决策和控制调用，排除复位、图像和文件写入。控制步数减少不保证计算耗时减少。

## 控制周期与短时接触

原生 CPU 世界支持一次提交多个物理步。用同一位置目标保持 10 步，按需传入 effort 叠加驱动力或力矩。

```python
from embuddies import World

w = World.load("examples/linear.json")
try:
    start = w.observe()
    span = w.control_interval([0.27], 10, epoch=start.epoch, until=start.tick + 9)
    for part, impulse, first, count in zip(w.labels, span.impulse, span.first, span.active_steps):
        print(part, impulse, first, count)
    print(span.end.tick)
finally:
    w.close()
```

- steps 取 1 到 100000。until 是最后允许启动子步的 tick，整个周期必须有效。Rust 在提交前检查暂停、版本和截止时间。模拟失败不会提交中间状态。成功会使旧的分支决策失效。计算时释放 Python GIL，同一世界的写入仍串行。只有末状态写入事件流。需要逐步干预时应缩短周期或直接用 step。
- impulse 是世界坐标系下作用在每个零件上的接触冲量向量，单位 N·s。平均接触力可用冲量除以周期秒数。相反方向的冲量会抵消。active_steps 统计求解器有接触记录的不同子步数，同一个子步的多点接触只计一次，零冲量接触也计入。first 从 0 开始，无接触时为 None。首次检测所在步的结束时间等于起始时间加 (first + 1) × timestep。
- record、Studio 原生轨迹导出和 collect 额外保存 part_impulse、part_steps、part_first，顺序见 interval_parts 属性，无接触偏移记为 -1。record 每行描述该动作，collect 的第 i+1 行观测描述第 i 个动作，第 0 行为无历史的复位状态。contact_force 仍指最后一个物理子步。原先的单步读取和 MuJoCo 参考采集不变。
- 在安装原生包的环境中运行 `python REPO/scripts/audit_control.py control.json` 可复现滑出台面的瞬时接触，并测量 1600 步滑台运动中逐步调用与周期提交的耗时。每项预热一次，交错执行五次取中位数，检查关节和自由体终态完全相同。仅计算物理和接口开销，不含图像、策略与磁盘。单步周期有额外统计开销。

## MuJoCo 对照流程

在 Linux、Python 3.12、Rust 1.88、C 编译器及可用 EGL 环境中运行。以下为源码工作流。CPU 物理接口按 MuJoCo 3.3.1 双精度头文件编译，不能加载 Warp 环境的动态库。

```bash
python -m pip install mujoco==3.3.1 numpy scipy trimesh==5.2.5 coacd==1.0.14 manifold3d==4.0.0 h5py Pillow fastapi uvicorn "pydantic>=2.8" httpx "torch>=2.5"
export PYTHONPATH=$PWD MUJOCO_GL=egl
export BLENDER=/path/to/blender  # 可选，不设置时跳过 Blender 测试
bash verify.sh
python examples/demo.py runs/base
python -m embuddies generate runs/base/scene.json runs/family --seed 9 --count 8 --backend mujoco
python -m embuddies collect runs/family/world_0000 runs/train.h5 --episodes 3
```

`verify.sh` 运行工作区检查、单测、编译 PyO3 模块并放到源码包。安装构建也可先装上述依赖和 maturin，再执行 `pip install --no-build-isolation --config-settings="build-args=--features reference" .`。仓库包含从 Embuddies 主项目 8317eea 提取的 Rust 工作区及独立迁入的表面内核。旧 Sculta 示例无需参与主流程。

## 编译和编辑

[示例](examples/demo.py) 同时包含滑动件、铰链门和自由物体。长度为米，质量为千克，角度为弧度，Z 轴向上，四元数顺序 wxyz。父体先于子体。body 的 pos 和 quat 相对父体，零件几何在 body 局部坐标下。body 和 part 的 id 全局唯一。

- [scene.py](embuddies/scene.py) 提供 edit、bake、compile_scene。支持 box、sphere、cylinder、外部 file、内联三角 mesh、沿递增 Z 路径平移截面的 Rust sweep、Manifold 并交差。外部资产相对于输入文件目录，需闭合且绕序正确。重新编译 file 类型时需保留外部文件，也可直接使用 baked.json。
- 关节支持 fixed、free、slide、hinge。给标量关节设置 kp 和 range 即创建位置驱动。Rust 原生路径用闭合表面计算惯量并分割凸单元，支持多零件自由刚体，见 [原生接触](docs/dynamics.md)。在 MuJoCo 对照路径中，视觉网格无质量且禁碰撞，碰撞体采用凸包或 CoACD 分解，MuJoCo 按密度估算惯量。近似分解及重叠零件可能引入质量误差，需按任务校准。
- [generate.py](embuddies/generate.py) 按 variations 声明的字段范围独立采样，记录种子和重试次数，筛掉初始穿透。仅检查能产生接触的碰撞对，不能保证可达性或任务成功。复用已有批次路径会报错。
- [World](embuddies/__init__.py) 提供 load、step、observe、snapshot、branch、restore 和 close。示例见 [八分支串并行一致性测试](tests/test_engine.py)。Rust 负责 CPU 世界、快照和分支。原生采集使用 Rust World，MJCF 对照采集使用独立的 Python MuJoCo 实例。

```bash
"$BLENDER" -b -P embuddies/blender.py -- build runs/base
# 在 design.blend 中修改现有零件、材质基色或修改器，保存后执行
"$BLENDER" -b runs/base/design.blend -P embuddies/blender.py -- export runs/base
python -m embuddies compile runs/base/edited.json runs/recompiled
```

保留零件 ID 和刚体父子关系。缩放请在零件层操作。增删零件请改 scene.json。回写的是求值后网格，原始参数树仍存放于 scene.json。暂不传递纹理节点或 Blender 刚体求解器设置。

## Rust CUDA 并行关节动力学

独立的 Rust NVPTX 后端与 CPU 共用关节方程，适用于无接触的关节跟踪训练。
安装启用 CUDA 的原生包后，运行 `python -m embuddies train runs/gpu --cuda-physics --worlds 1024 --updates 10`。
支持 PPO、行为克隆、耦合关节和前馈力矩。追加 `--contacts` 启用 Rust GPU 接触求解，支持球体、定向盒、圆柱、凸网格、组合刚体和摩擦反馈。配置 Panda 资产后，使用 `python -m embuddies.cuda_pick_audit pick.json` 验证 GPU 闭环抓取。
[构建与验证](docs/cuda.md)

## Warp 与 Isaac Lab 对照

另用 CUDA Python 环境安装 [GPU 依赖](requirements-gpu.txt)，从仓库运行脚本。避免把这个环境的 MuJoCo 放进 CPU 包的搜索路径。

```bash
python embuddies/warp_batch.py runs/base/world.xml --lab --count 16 --steps 500
```

[适配层](embuddies/lab_task.py) 用 Isaac Lab 官方 Action、Observation、Event、Reward、Termination、Curriculum 管理器。Torch 直接读写 Warp 的控制量和关节状态。物理由 MuJoCo Warp 推进，无需启动 Isaac Sim。去掉 --lab 可单测 Warp。该脚本针对同一拓扑扫描不同恒定控制量，按首次达标累计回报，全时长对比同版本 CPU 末态。课程等级只在批末计算，未执行多轮训练。没有测量端到端训练加速比。

## 数据约定与验证边界

[采集器](embuddies/dataset.py) 支持自定义 policy(obs, goal)。默认策略直接发送目标关节位置。task.goal 按驱动顺序给出，tolerance 为归一化最大误差，horizon 单位为控制步。默认每 10 个物理步采样一次。控制器可用状态含仿真真值。课程调整初始位置和摩擦扰动范围。

HDF5 根节点保存 scene.json、world.xml、版本。data/demo_i 下有 T 个 actions、rewards、terminated、truncated 和 T+1 帧 observations，包含 time、qpos、qvel、ncon、世界坐标下逐刚体接触合力 contact_force、RGB 和以米计的深度。记录的是控制边界瞬时力，不是区间冲量。文件写完后原子替换，使用不同输出名保留历史批次。此格式为项目自定义。

L40S 验证使用 Blender 4.5.15、CPU MuJoCo 3.3.1、Warp 后端 MuJoCo 4.2.0、Warp 1.20.1 和 Isaac Lab 3.1.0。服务器只加载管理器依赖，复用已有 Torch 2.9.0+cu128，未验证完整 Isaac Lab 安装。13 项 Rust 和 7 项 Python 测试通过。16 路各 500 步的 GPU 与同版本 CPU 末态 qpos 最大绝对差约 1.22e-4。仅验证驱动与数据链路，未验证机器人抓取、真实传感器或策略泛化。
