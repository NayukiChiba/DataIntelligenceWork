# DataIntelligenceWork

「从数据到智能」课程结课实践项目。当前从米游社观测枢的角色「配音展示」采集中文语音、整理说话人标注，并通过终端界面和 HTTP API 提供查询。

## 使用指南

- [启动项目](./guide/getting-started.md)介绍 Web、CLI 和 TUI 的启动方式。
- [运行配置](./guide/configuration.md)说明数据路径、服务地址和采集设置。
- [语音采集与标注](./guide/voice-collection.md)说明数据来源、导入方式和输出格式。
- [逐句说话人识别](./guide/speaker-recognition.md)说明训练数据的筛选和剧情音频的识别流程。

## 接口与开发

- [HTTP API](./api/http.md)提供服务端点、请求参数和调用示例。
- [命令行参数](./guide/command-line.md)列出启动、采集、切分和质量分析的全部参数。
- [语音数据质量分析](./guide/data-quality.md)记录全量检查和试听复核进度。
- [Python API](./api/python.md)说明项目内的统一导入方式和语音用例。
- [开发与文档](./guide/development.md)介绍代码目录、检查命令及文档构建和发布。

## 课程提交

参见[结课要求](./course/requirements.md)，其中记录汇报、录屏和提交包的格式。
