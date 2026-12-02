# 实时说话人悬浮窗

在 Windows 播放中文配音内容时，悬浮窗显示当前音频窗口的预测角色和置信度。Rust 通过 WASAPI 采集默认播放设备的系统混音，FastAPI 使用现有说话人模型，Vue 3 通过 Tauri 桥接显示结果。音频窗口在内存中处理。

## 启动

需要 Windows 10 或 11、WebView2、Rust MSVC 工具链、Visual Studio C++ 构建工具、Node.js、uv 和项目权重。先在根目录运行。

```powershell
uv sync --locked
npm --prefix dashboard ci
npm --prefix dashboard run build
cargo run --locked --manifest-path desktop/Cargo.toml
```

桌面端会启动自己的本地 Python 服务，监听临时环回端口。在窗口顶部可暂停、继续或关闭，拖动标题栏空白处或底部手柄可移动位置。关闭窗口会结束采集和该窗口启动的服务。

模型读取 `outputs/weights/speaker_cnn/latest.json` 指向的最佳权重。缺少权重时，参照[说话人模型设计与训练](./speaker-model.md)完成一次训练。浏览器可以通过 `uv run -m main` 查看 API 状态，系统音频采集由桌面端提供。[HTTP API](../api/http.md#实时说话人识别)

## 如何解读结果

默认使用 3 秒窗口，每收到 1 秒新音频做一次预测。因此角色切换可能出现数秒延迟。多个应用同时发声、多人重叠对白、配乐和训练集外的说话人都可能导致误判。切换默认播放设备后，可暂停再继续，重新连接设备。

以固定测试集为基准，现有模型准确率为 85.76%，Macro-F1 为 0.8209。按既有 0.5 阈值，962 条中接受 783 条，覆盖率为 81.39%，其中 744 条正确，接受样本准确率为 95.02%。

90% 可以作为固定测试集的全量准确率目标。悬浮窗的效果需要另用未参加训练的、有说话人标注的剧情录音验证。报告时同时给出全量准确率、Macro-F1、覆盖率和错例。可在验证集上比较背景音增强和预训练说话人嵌入，再对固定测试集运行最终评估。
