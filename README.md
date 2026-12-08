# 4DGS Viewport Prediction

[中文](#中文) · [English](#english)

<a name="中文"></a>

模型结合过去 5 秒的头部运动和预录制 4D 高斯场景，预测用户未来的观看位置与朝向。论文在 ViewGauss 和 GaussAV 上评估 1、3、5 秒的预测效果。

## 数据集设置

| 设置 | [ViewGauss](https://github.com/Cedarleigh/ViewGauss-DataSet) | [GaussAV](https://github.com/hq2048/GaussAV) |
| --- | --- | --- |
| 头动采样与场景对齐 | 10 Hz，按记录中的播放帧映射到重建时间 | 30 Hz，轨迹帧号与视频帧号一一对应，第 `f` 帧的归一化重建时间为 `f/(T−1)` |
| 5 秒头动历史与预测窗口 | 50 个位姿，从索引 49 起，每 1 帧取一个窗口 | 150 个位姿，从索引 149 起，每 2 帧取一个窗口 |
| 记忆采样（每秒选 6 帧） | 帧索引 0、2、4、5、7、9 | 帧索引 0、6、12、17、23、29 |
| 观看记录划分（训练 / 验证 / 测试） | 每次划分 21 / 7 / 7 条，共 35 条 | 每次划分 18 / 6 / 6 条，共 30 条 |
| 预测器输入的协方差通道顺序 | `xx, xy, xz, yy, yz, zz` | `xx, yy, zz, xy, xz, yz` |
| 贡献图训练与离线视图评测使用的渲染视场角（FoV） | 50° | 80° |

帧索引从 0 开始，`T` 为视频总帧数。公开示例默认使用 ViewGauss 配置。

## 代码入口

[数据预处理](preprocessing/) · [视角预测模型](motion_query_pose/motion_query_predictor.py) · [训练](motion_query_pose/train.py) · [推理](motion_query_pose/predict.py) · [评测](motion_query_pose/metrics.py)

<a name="english"></a>

The model uses the past 5 seconds of head motion and a prerecorded 4D Gaussian scene to predict the viewer’s future head position and orientation. We evaluate predictions at 1, 3, and 5 seconds on ViewGauss and GaussAV.

## Dataset settings

| Setting | [ViewGauss](https://github.com/Cedarleigh/ViewGauss-DataSet) | [GaussAV](https://github.com/hq2048/GaussAV) |
| --- | --- | --- |
| Head-pose sampling and scene alignment | 10 Hz. Each playback frame in the viewing record maps to its reconstruction time. | 30 Hz. Trajectory frame indices match video frame indices. Frame `f` maps to normalized reconstruction time `f/(T−1)`. |
| 5-second head-pose history and prediction window | 50 poses. The first prediction starts at frame 49, and the window advances by 1 frame. | 150 poses. The first prediction starts at frame 149, and the window advances by 2 frames. |
| Memory sampling (6 frame indices within each second of history) | 0, 2, 4, 5, 7, 9 | 0, 6, 12, 17, 23, 29 |
| Viewing records per split (train / validation / test) | 21 / 7 / 7 out of 35 records | 18 / 6 / 6 out of 30 records |
| Covariance channel order in the predictor input | `xx, xy, xz, yy, yz, zz` | `xx, yy, zz, xy, xz, yz` |
| Rendering field of view (FoV) for contribution-map supervision and offline viewport evaluation | 50° | 80° |

Frame indices start at 0, and `T` is the total number of video frames. The public example uses the ViewGauss configuration by default.

## Code

[Preprocessing](preprocessing/) · [Viewport predictor](motion_query_pose/motion_query_predictor.py) · [Training](motion_query_pose/train.py) · [Inference](motion_query_pose/predict.py) · [Evaluation](motion_query_pose/metrics.py)
