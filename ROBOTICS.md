# 机器人训练与实拍数据工作流

原生版的示教与行为克隆见 [Rust Mimic](docs/mimic.md)。以下参考版面向 Linux x86-64 和受信任的本地模型。Rust 管理场景事务、mjSpec 位置编辑、资源校验、批量动作分发和世界状态。Python 编排训练、模型适配、网格处理与数据采集。MuJoCo 负责动力学。仓库不分发商业资产、机器人模型、用户数据和训练权重。

## 从生成环境到闭环测试

Python 3.12、Rust 1.88、C 编译器、EGL、匹配驱动的 CUDA Torch。先在独立环境安装 MuJoCo 头文件，避免在隔离构建中找不到头文件。

```bash
python -m pip install "mujoco==3.3.1" "maturin>=1.8,<2"
python -m pip install --no-build-isolation --config-settings="build-args=--features reference" ".[learning]"
export MUJOCO_GL=egl
emb-engine train runs/arm --dof 3 --updates 240 --seed 7
emb-engine train runs/bc --mode bc --updates 20
emb-engine train runs/custom --train runs/arm/arm0/world.xml runs/arm/arm1/world.xml --test-xml runs/arm/arm4/world.xml
python -m embuddies.predict runs/visual
```

在仓库根目录执行源码版本前先运行 `bash verify.sh`，或在仓库外使用安装的 wheel。传 --device cpu 可在不使用 CUDA 的情况下运行 train。各次实验使用新的输出目录。训练会写出 policy.pt 和 report.json，读回权重后再评测。不要加载来源不可信的权重或场景文件。

- [训练器](embuddies/learn.py) 使用固定时域、GAE、裁剪 PPO 或行为克隆。默认生成四种连杆长度训练，在第五种长度上闭环测试。自定义 MJCF 须使用具名、限幅、单位传动的标量关节位置驱动，训练模型需有一致的关节布局、驱动顺序及控制范围。目标从归一化控制区间内采样。该训练器针对关节跟踪，未定义任意物体操作奖励。
- [Rust Batch](engine/crates/emb-python/src/batch.rs) 每世界一条常驻线程，整批预检后派发，执行时释放 GIL。支持按掩码重置、控制降频和失败关闭。32 路 CPU 物理 + CUDA 策略与独立的 Warp GPU 物理路径分别测试，两者不能混用动态库。
- [多模态实验](embuddies/predict.py) 自动采集 40 条专家和 24 条探索轨迹。红色信号的两个坐标符号决定两个关节的目标方向，match/mirror 指令控制同向或反向。RGB 与指令条件策略、EMA 目标编码器的动作条件潜变量预测、关节状态动力学模型联合训练。规划器有数值目标及本体状态，枚举 49 组动作预测三步。它是显式状态模型的 MPC 基线。上述模型属于小规模研究验证，无通用语言理解或预训练大模型权重。
- 数据按用途区分。collect 是 T+1 帧 RGB-D/力反馈与 T 步控制。predict 的 paired.h5 存每段 T+1 帧 RGB 和缩放速度的状态、T 个动作及指令。mimic 的 isaaclab 后端使用 Isaac Lab EpisodeData。三种文件不可直接互换。

## Isaac Lab Mimic 和自有机器人

安装与本机兼容的 Isaac Lab 3.1.0 管理器与 Mimic 依赖，使用含 MuJoCo 3.3.1 的独立环境。服务器实测环境使用 Torch 2.9.0+cu128、Warp 1.20.1、usd-core 26.11、ovstorage 0.5.0、antlr4-python3-runtime 4.9.3。仅使用官方 Python 模块，未启动完整 Isaac Sim。若整包解析造成依赖冲突，另建训练环境并分别安装所需模块。requirements-gpu.txt 仅供独立 Warp 实验使用。

```bash
python -m embuddies.mimic "$ROBOT_XML" "$END_EFFECTOR_BODY" runs/retarget --backend isaaclab
python -m embuddies.imitate "$ROBOT_XML" "$END_EFFECTOR_BODY" runs/retarget
```

示例使用带 home 关键帧的机械臂。通过机器人驱动表区分关节与肌腱。末端坐标、关节参考和工作范围必须自行校准。mimic.retarget 接受 T×4×4 末端参考轨迹和源/目标坐标变换，调用官方对象坐标迁移函数，和齐次矩阵结果交叉验证。track 采用阻尼微分逆解。命令行使用程序生成的参考轨迹，不含人类示教、完整子任务自动切分或抓取判定。imitate 逐条划分数据，用当前关节位置和期望末端位置学习闭环位置指令。测试时只输入目标序列与反馈，不读专家动作。

## 运行时编辑与资产

```python
from embuddies.live import Session
from embuddies.robot import chain

session = Session(chain(3))
try:
    obs = session.step([0.1, 0.2, 0.1], version=0)
    version = session.patch({"link0": {"pos": [0, 0, .25]}}, version=0)
    version = session.patch({"bar1": {"density": 750}}, version=version)
    obs = session.step([0.2, 0.1, 0.3], version=version)
finally:
    session.close()
```

位置编辑用 Rust 调用官方 mjSpec 解析、修改、编译，几何或材料编辑走全量编译。新世界接受旧积分状态后才切换。只支持自包含模型和相同拓扑，不能热换关节、父子层级或自由体位姿。旧版本动作被拒绝。会话结束时清理暂存目录，长期保留应另行保存 scene 描述和资产。

`Catalog.remote(root, url, digest)` 校验可信来源给出的索引 SHA-256。索引格式为 {"assets":[...]}，每项需有 id、version、url、sha256、format、license，可选 meters_per_unit 和 tags。search 按标签组合查询，part 按版本懒加载并返回可放入 parts 的字典。compile_scene 的 root 指向缓存目录。只接受 HTTPS、独立 STL/PLY/OBJ/GLB 文件、256 MiB 以下内容。下载前需有使用许可。哈希保证与可信清单一致，不验证资产使用权或第三方解析器安全性。测试使用本机临时 TLS 服务和生成网格，不依赖外部资产商。

## 实拍数据与迁移

```bash
python -m embuddies.transfer capture/input.json runs/capture
```

输入为已对齐 RGB-D。路径相对清单，内参以像素为单位，深度乘 depth_units_m 后为米。

```json
{"model":"aligned_rgbd","size":[640,480],"intrinsics_px":[525,525,319.5,239.5],
 "depth_units_m":0.001,"frames":[{"rgb":"rgb.png","depth":"depth.png","time_s":0.0}]}
```

所有帧进入 real.h5。第一帧按局部深度变化自适应细分，生成静态表面碰撞代理。reconstruct 可传入 4×4 光学相机到世界变换。默认使用约定坐标，不具备实物外参。保留每 8×8 像素网格中的一个采样位置做射线检查。报告命中数和命中条件下的深度误差。遮挡区域、背面、动态语义和材质参数均未从单帧恢复。

transfer.identify 输入复位后 T 个控制量、T+1 个实测关节位置及控制降频，按 70/30 时间划分估计标量关节黏性阻尼。transfer.shadow 检查离线轨迹的驱动名、时序、限幅及变化率。两者均不连接机器人。真机迁移还需要标定、时间同步、独立碰撞和安全控制以及真实回放验证。
