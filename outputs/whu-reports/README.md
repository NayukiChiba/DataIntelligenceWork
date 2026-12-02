# 武汉大学课程设计报告

`course_report.tex` 是报告正文，`course_references.bib` 是参考文献。XeLaTeX 编译产物位于 `build/course_report.pdf`。学号、姓名、专业、指导教师和声明签名留给提交者填写。

封面与排版依据项目提供的武汉大学课程设计报告书写规范。根目录的 `WHUExperiment.cls` 来自 Nagico 的实验报告模板，版本固定为 `7d75e3d57b9028663f6751b32af1297a58bf36cd`。[模板仓库](https://github.com/Nagico/WHUExperiment) · [模板发布及许可](https://www.overleaf.com/latex/templates/wuhan-university-experimental-report-template/vppdmzvtjdpj)

## 编译

在 `outputs/whu-reports/` 中运行。

```powershell
latexmk -xelatex -interaction=nonstopmode -halt-on-error -outdir=build course_report.tex
```

编译使用 TeX Live、宋体、黑体和 Times New Roman。报告从本地 `figures/` 读取三张图。全量实验图表在 `../figures/`，逐窗口验收记录在 `../reports/speaker_custom/20261202T145919Z_ef1823b1/benchmark.json`。[在线实验记录](https://swanlab.cn/@NayukiChiba/data-intelligence-work/runs/20261202T145919Z_ef1823b1)
