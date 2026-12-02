# 说话人模型设计与训练

## 模型分工

| 模型 | 训练方式 | 用途 |
| --- | --- | --- |
| CAM++ | 冻结预训练声纹编码器，在本项目的训练集上拟合分类头 | 评估基线和默认实时识别 |
| 自研时序模型 | 使用 Log-Mel 和从随机参数开始训练的残差时序卷积、注意力统计池化 | 通过评估门槛后用于实时识别 |

模型实现位于 `src/infrastructure/training/cam/` 和 `src/infrastructure/training/custom/`。音频解码、基准混音、权重读写和指标记录由 `training/shared/` 提供。早期 CNN 的训练方式可在 [Git 历史中的模型文档](https://github.com/NayukiChiba/DataIntelligenceWork/blob/9bfa7cf/docs/guide/speaker-model.md)查阅。

## 训练与验收

在仓库根目录安装锁定依赖后执行。

```powershell
uv sync --locked
uv run --locked -m main train-cam-speaker
uv run --locked -m main train-custom-speaker
uv run --locked -m main evaluate-custom-speaker <run_id>
```

CAM++ 权重和配置见[实时说话人配置](./configuration.md#实时说话人配置)。两条路线都从正式样本清单获取训练、验证和测试数据。自研模型使用 16 kHz、最长三秒的音频，从随机初始化开始训练。干净测试、模拟混音和已标注的剧情窗口均与 CAM++ 使用同一套对照数据。

门槛为干净测试至少 885／962 正确、模拟混音至少 814／962 正确、43 个剧情窗口至少 29 个正确且至多 1 个误判。评估通过时发布该自研权重，日常识别默认使用已经发布的权重。

## 产物

| 位置 | 内容 |
| --- | --- |
| `outputs/weights/speaker_live/camplus.npz` | CAM++ 分类头 |
| `outputs/reports/speaker_realtime_eval/camplus_calibrated.json` | CAM++ 固定评估 |
| `outputs/weights/speaker_custom/<run_id>/best.pt` | 自研最佳轮次与校准参数 |
| `outputs/figures/speaker_custom/<run_id>/` | 自研训练与验证曲线 |
| `outputs/reports/speaker_custom/<run_id>/` | 逐轮记录、固定测试和剧情验收 |

SwanLab 和本地曲线使用同一份逐轮指标。使用 WAV、MP3 或逐句时间轴的方法见[模型调用](./speaker-inference.md)。
