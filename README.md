# 4DGS Viewport Prediction

模型结合过去 5 秒的头部运动和预录制 4D 高斯场景，预测用户未来的观看位置与朝向。论文在 ViewGauss 和 GaussAV 上评估 1、3、5 秒的预测效果。

## 数据集设置

| 数据集 | 头动采样率 | 5 秒历史 | 预测窗口步长 | 渲染视场角 |
| --- | ---: | ---: | ---: | ---: |
| [ViewGauss](https://github.com/Cedarleigh/ViewGauss-DataSet) | 10 Hz | 50 帧 | 1 帧 | 50° |
| [GaussAV](https://github.com/hq2048/GaussAV) | 30 Hz | 150 帧 | 2 帧 | 80° |

公开示例默认使用 ViewGauss 配置。两个数据集的时间对齐、轨迹划分和高斯特征编码见[完整实验设置](docs/dataset-settings.md)。

## 代码入口

[数据预处理](preprocessing/) · [视角预测模型](motion_query_pose/motion_query_predictor.py) · [训练](motion_query_pose/train.py) · [推理](motion_query_pose/predict.py) · [评测](motion_query_pose/metrics.py)
