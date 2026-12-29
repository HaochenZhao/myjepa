# myjepa

[English](README.md) · [动作策略](rgb/policy.py) · [视觉算法](rgb/vision.py) · [测试报告](reports/rgb/rgb-test-1798549088498491896/summary.json)

用一套 **4,335 字节的纯 RGB 启发式策略**完成五项机器人操作。全部使用 CPU MuJoCo，无示教、无神经网络、无梯度下降。开发时由 coding agent 根据随机仿真的错误修改 Python 规则，不训练权重。

[![五项任务同步成功回放](media/five-tasks.jpg)](media/five-tasks.mp4)

[观看五联屏演示](media/five-tasks.mp4) · [下载 MP4](https://raw.githubusercontent.com/HaochenZhao/myjepa/main/media/five-tasks.mp4) · 14 秒。每栏取自对应留出任务的第 0 回合，展示视角独立于策略输入。各栏按自己的仿真时钟变速播放，同时结束。

实验参考 [INTACT-Zero](https://roboparty.github.io/INTACT-Zero/) 和 [Jiayi Weng 的挑战](https://x.com/Trinkle23897/status/2137792253796175998)。这是自建、带可见标记的仿真工作区，不是官方测评或真机成绩。

## 独立测试

冻结代码后每项新抽 5,000 回合，合计 **24,980/25,000（99.92%）**。

- JEPA 字母排列：4,995/5,000（99.90%）
- 双手夹持魔方、顶层转动 90°：5,000/5,000（100%）
- 直立白板笔插入：4,999/5,000（99.98%）
- 两只耳机分别入槽并关盖：4,999/5,000（99.98%）
- 两次外力推开 J 后完成排列：4,987/5,000（99.74%）

20 次失败全部保留：第六轴逆解超限 11 次、臂间碰撞 4 次、超时 5 次。各项单侧 99% 精确二项下界最低 99.518%；假设按指定分布独立抽样，五项经 Bonferroni 校正后同时覆盖率至少 95%。

每批先抽独立 128 位随机根，合并回合编号、任务编号与拆分位，仿真前生成完整清单。开发种子为偶数、测试为奇数。开发物体初始偏航在 ±1.5 rad，测试绝对值在 [1.6, π]；测试位置、质量、摩擦范围更宽且偏向边界，扰动时机也不同。见[布局](jointed/layout.py)、[采样](scene.py)、[判分](jointed/sim.py)和[批次记录](reports/rgb)。

## 运行

需要 Linux、Python 3.13、`uv`、支持 C++17 和 OpenMP 的 g++。不需要显卡和显示器；首次运行会编译 CPU 相机。不要用 `-O` 禁用校验。

```sh
git clone https://github.com/HaochenZhao/myjepa.git
cd myjepa
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python -r requirements.txt
source .venv/bin/activate
python -m rgb.check
python -m rgb.evaluate train -n 500 -j 8
python -m rgb.evaluate test -n 5000 -j 8
```

`-n` 是每项回合数，快速试跑可调小。完整评测后若某项低于 99%，程序返回 1 并保留结果。复现已公布配置时，按对应 `config.json` 添加 `--root`，拆分和样本数须相同；复现不算新的独立测试。下方路径请换成上面两条命令打印的实际目录：

```sh
TRAIN=runs/rgb-train-REPLACE_ME
TEST=runs/rgb-test-REPLACE_ME
python -m rgb.audit "$TRAIN" "$TEST"
python -m rgb.film "$TEST" --index 0
python -m rgb.offline "$TEST"/inputs/*
python -m rgb.film "$TEST" --task push --index 0 --video
```

审计脚本重建每个回合并检查代码哈希、训练测试互斥和统计结果。离线重放只读保存的 RGB 图和任务指令，不导入 MuJoCo，核对策略指令哈希；相机等待、逆解和底层伺服不在该哈希内。

只复现视频时，可用公开测试根种子重放每项的首个回合，再将实际目录填入第二条命令。[五联屏脚本](rgb/showcase.py)会逐条对照评测记录，若任一任务失败则停止，不替换样本。

```sh
python -m rgb.evaluate test -n 1 -j 5 --root 164517766511145820009721750730625900042
python -m rgb.showcase runs/rgb-test-REPLACE_ME --samples 16 --threads 4
```

## 能力边界

`play(task)` 只接收任务指令和请求的 RGB 图，不接收物体身份、目标位姿、深度、掩码、随机种子或推扰通知。普通和扰动 JEPA 共用 `play('jepa')`。通过颜色筛选、轮廓复数矩和标定相机反投影估计位姿。字母任务闭爪前用腕部图像复测，发现偏离就撤回重拍；其余三项只在开始拍一次俯视图，之后开环执行。

字母目标线、槽口、笔帽朝向、耳机左右身份都有**可见颜色标记**。假设固定相机标定、已知尺寸与配色、物体初始平放或直立。结果只适用于适配固定机械臂的工作区，不代表无标记物体、任意布局或真机表现。魔方只有一个可转动层，耳机也使用同一对机械臂，夹具和伺服未做真机标定。

代码大小包括动作策略、视觉与[标定](rgb/calibration.py)，不包括 NumPy、渲染器、通用逆解、伺服、仿真或评测。`jointed/` 提供物理模型和旧版位姿基线；根目录脚本是早期笛卡尔基线。纯 RGB 实验使用 `rgb` 模块入口。

机械臂运动链与惯量参考 [MuJoCo Menagerie 的 AgileX PiPER](https://github.com/google-deepmind/mujoco_menagerie/blob/main/agilex_piper/piper.xml)，保留[上游 MIT 声明](jointed/PIPER_LICENSE)。
