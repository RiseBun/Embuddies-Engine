# Engine Studio 使用指南

Studio 在Windows 或 Linux 主机上提供场景设计、机构编辑、物理回放和关节跟踪训练。客户端只需要浏览器和 SSH 转发。服务只监听回环地址，定位是单用户工作台。浏览器请求包含防跨站校验，仍需信任同机用户。不要经公网反向代理发布。每个工作目录只启动一个进程。

## Rust 原生工作台

默认构建只需要 Rust、Python 和工作台依赖。安装后切到源码目录外运行。

```bash
python -m pip install ".[studio,learning]"
emb-studio --runtime rust --root runs/native-studio --port 8098
```

通过浏览器访问 http://127.0.0.1:8098 。如果在服务器启动，用 SSH 将该端口转发至本机。右上角显示 Rust 原生。原生版使用 history-rust.json，参考版使用 history.json。可导出 scene.json 并导入另一工作台，历史版本和训练任务不会自动迁移。

1. 创建参数化机械臂或导入自包含 JSON、封闭二进制 STL。使用 EUA 文本生成须配置可用的模型服务。
2. 选择零件并修改材质、尺寸、质量密度或位置。材质视图使用浏览器 Three.js。切换到 Rust 物理视图查看求解器实际使用的几何。
3. 原生版使用 Rust 生成盒体、球体、圆柱、扫掠网格并验证三角面。STL 读取使用 Trimesh。圆柱与球、完整支撑面的接触使用解析计算，其余圆柱接触使用 48 边棱柱。新建网格和扫掠由 Rust 分割为凸单元，接触和深度相机共享空腔与零件编号。每件上限 128 个单元，每单元最多 512 个顶点。超限时需简化或拆件。旧版 convex_hull 仍会填平凹陷。旧版 physics.json 记录的盒体近似保持不变。仿真面板可选弹簧阻尼，保存会创建新版本。刚度和阻尼按每个接触点计算，示例值未经实物标定。
4. 配置关节目标，执行 RUA 或训练并回放策略。RUA 使用 6 轮决策，每轮并行比较 8 个未来。执行完毕后在导出菜单选择训练轨迹 HDF5。后端按控制序列重新模拟，逐帧核对关节、物体状态与速度后返回文件。
5. HDF5 含初始场景、碰撞场景和完整时间线，以及 48 组动作后观测。每组对应 10 个物理步，接触力为最后一步的平均值。相机输出是原生物理几何的 RGB、深度、法线和部件编号。初始状态在 trace_json 中。

原生版当前支持位置驱动与简单自由刚体，Panda 操作、MJCF 和 Warp 仍使用参考构建。参考版通过 `--runtime reference` 选择。在安装原生包的环境中，从源码目录外执行 `python /path/to/scripts/verify_native_studio.py` 可复测。

## 参考工作台

先按 README 构建本地扩展。也可以在已安装 MuJoCo 3.3.1 和 maturin 的 Python 3.12 环境中执行下列安装步骤，然后切到源码树以外的路径使用安装包。

```bash
python -m pip install --no-build-isolation --config-settings="build-args=--features reference" '.[studio,learning]'
export MUJOCO_GL=egl OMP_NUM_THREADS=1
emb-studio --root "$HOME/engine-projects/demo" --port 8096 \
    --endpoint http://127.0.0.1:8000/v1 --model Qwen/Qwen3.8-27B-FP8
```

在个人电脑上执行 `ssh -N -L 127.0.0.1:8096:127.0.0.1:8096 your-host` 并打开 [Studio](http://127.0.0.1:8096/)。SSH 会话需保持连接。已有源码环境可直接用 `python -m embuddies.studio`。模型服务需支持结构化 JSON 输出。手工创建、导入、编辑、RUA 和训练不需要模型在线。

## 第一次使用

1. 左侧输入描述，例如“生成一个四关节蓝色机械臂，桌面放两个橙色圆柱”，点击 **生成新场景**。EUA 提交受约束的场景计划。校验类型、尺寸、位置、目标及初态后保存。失败会给模型一次修正物理布局的机会。也可以选择轴数直接新建。
2. **导入** 接受自包含场景 JSON 或二进制 STL。场景 JSON 建立新版本。STL 用作当前世界的新物体。单次请求上限 3 MB。导入前确认坐标、尺寸和模型来源。此入口不接受外部文件路径或可执行脚本。
3. 在场景层级点选零件，右侧 **属性** 修改位置、颜色、相对缩放、密度或摩擦，点击 **保存并验证**。每次成功编辑会产生新版本。顶部可切换历史版本，旧策略仍归属于旧版本。拖动视口改变视角，滚轮缩放。画面由服务器 MuJoCo EGL 渲染。
4. **仿真** 中设置关节目标，点击 **运行 RUA**。六轮决策各评估八条候选动作。主世界在评估期间执行公共前缀。读时间线查看误差。这里运行的是有模型的短时分支控制器，目标来自显式关节指令。
5. 在 **训练** 选择 PPO 或行为克隆。初次可选 Rust ×32。Warp ×128 需要下方隔离环境。调整更新轮数，点击 **开始训练**。训练采样随机目标，保留另一组目标评测。训练完成点 **运行已训练策略**，在当前场景指定的目标上用 Rust 物理后端回放。播放会替换当前版本的 trace.json，保留之前轨迹请提前导出。
6. **导出** 可获取场景、MJCF、时间线、最近一次训练报告和策略。GPU 训练完成双后端复测后可下载 paired.json、rust.json、warp.json。后两份含逐目标判定、归一化终态和最后五步最大误差。评测输入由策略、评测 XML 的 SHA-256、随机种子和形状共同标识。自包含 XML 的哈希不覆盖外部引用文件。

## GPU 训练和复核

在同一 Python 解释器下为 Warp 创建隔离目录，保留宿主 Torch 和 Embuddies。不要将该目录放入 Studio 主进程的 PYTHONPATH。为确保二进制兼容，本项目把 CPU 和 CUDA 后端分开加载。需 NVIDIA CUDA 设备。Rust 模式仅将物理仿真置于 CPU，Studio 训练网络仍使用 CUDA。

```bash
export EMB_WARP_PATH=/tmp/emb-warp-libs
python -m pip install --target "$EMB_WARP_PATH" mujoco-warp==4.2.0
# 之后再启动 emb-studio。手动复测已有的同一份策略时，以下两步顺序均可。
PYTHONPATH="$EMB_WARP_PATH:$PYTHONPATH" python -m embuddies.audit world.xml job-dir --backend warp
python -m embuddies.audit world.xml job-dir --backend rust
```

每份 job 目录须包含训练生成的 policy.pt 与 report.json。两个后端各运行 32 次闭环控制，每次执行 10 个物理步。Rust 对末五次反馈逐轴检查，归一化绝对误差必须始终严格小于 0.1。MAE 取最终一步。回放时间线使用模型自身的关节单位，达标阈值为 0.1。示例的控制范围为 ±1 rad，因此两者数值可直接比较。其他行程需区分量纲。

## 适用边界

- 自动设计支持 2 至 6 轴串联臂及最多 8 个盒体、圆柱或球体。夹指为固定几何。当前任务是关节跟踪，无法用它判断抓取或放置是否成功。
- PPO 使用目标条件策略，行为克隆以直接目标命令为示范。两种方法均用关节状态和速度。视觉模型、Mimic 和实拍数据工具见 [机器人训练](ROBOTICS.md)，尚未整合到这个训练面板。
- 任一版本的策略任务都需要受限标量位置驱动器。不保证任意真实机械臂、外部 MJCF、多指手或柔性接触均可迁移。当前评测不构成真机安全认证。
- 每个工作台只同时管理一项训练。服务器重启前先停止训练。版本、模型和完整任务日志保存在指定根目录，不提交到仓库。关闭浏览器不会停止服务器训练。

## 原生 Panda 夹持演示

在启动原生 Studio 前将 EMB_PANDA_XML 指向本地 Menagerie 的 panda.xml，保留旁边的 assets 目录。
点击「Panda · 夹持与抬升」会创建一个新版本并记录 500 步。按播放查看，选择 trajectory.h5 下载。
方块预放在两指之间，以双侧接触、脱离支座并抬高 70 mm 为判据。左右手指联动，第九轴跟随第八轴。
演示使用碰撞网格显示机器人。重新运行 RUA 会用关节跟踪结果替换当前回放，建议先导出。
原有参考版操作任务仍需 MuJoCo。详见 [动力学说明](docs/dynamics.md)。
