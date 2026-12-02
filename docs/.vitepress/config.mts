import { defineConfig } from 'vitepress'

export default defineConfig({
  title: 'DataIntelligenceWork',
  description: '从数据到智能课程实践项目文档',
  lang: 'zh-CN',
  base: process.env.DOCS_BASE || '/',
  themeConfig: {
    nav: [
      { text: '首页', link: '/' },
      { text: '使用指南', link: '/guide/getting-started' },
      { text: 'API', link: '/api/http' },
      { text: '课程要求', link: '/course/requirements' }
    ],
    sidebar: [
      {
        text: '使用指南',
        items: [
          { text: '启动项目', link: '/guide/getting-started' },
          { text: '命令行参数', link: '/guide/command-line' },
          { text: '运行配置', link: '/guide/configuration' },
          { text: '语音采集与标注', link: '/guide/voice-collection' },
          { text: '逐句说话人识别', link: '/guide/speaker-recognition' },
          { text: '说话人模型设计与训练', link: '/guide/speaker-model' },
          { text: '实验结果与错误分析', link: '/guide/experiment-results' },
          { text: '说话人模型调用', link: '/guide/speaker-inference' },
          { text: '实时说话人悬浮窗', link: '/guide/speaker-overlay' },
          { text: '语音数据质量分析', link: '/guide/data-quality' },
          { text: '数据处理与样本构造', link: '/guide/sample-preparation' },
          { text: '开发与文档', link: '/guide/development' }
        ]
      },
      {
        text: '接口参考',
        items: [
          { text: 'HTTP API', link: '/api/http' },
          { text: 'Python API', link: '/api/python' }
        ]
      },
      {
        text: '课程提交',
        items: [{ text: '结课要求', link: '/course/requirements' }]
      }
    ],
    outline: {
      label: '页面导航'
    },
    search: {
      provider: 'local'
    }
  }
})
