# LaTeX 文档

在 Overleaf 中将编译器设为 **XeLaTeX**。源码使用 `ctexart`，排版设置会自动选择本地 Windows 字体或 Overleaf 提供的 Fandol、TeX Gyre 和 Latin Modern 字体，无需修改源码。

1f 现以仓库根目录的 `1f手改版.tex` 为准，三份 `1f_*.tex` 均由该稿直接拆分或复制，正文不经过 Markdown 转换。`manual_sources.json` 记录手改稿来源，生成工具会优先使用手改稿，避免旧 Markdown 覆盖修改。

| 主文件 | 内容 |
| --- | --- |
| `1f_algorithm.tex` | ISTA 与 FISTA 的算法描述、子程序、关键行解释及分布式原理。 |
| `1f_performance.tex` | 1f 的全部实验说明与分析。 |
| `2d_algorithm.tex` | 并行定价修正单纯形法的算法描述与两种定价策略。 |
| `2d_performance.tex` | 2d 的全部实验说明与分析。 |
| `1f_report.tex`、`2d_report.tex` | 算法和性能两部分合并后的完整报告。 |
| `preamble.tex` | 共用排版设置。 |
| `figures/` | 原报告图表的矢量 PDF。 |

上传本目录的全部文件后，选择需要编译的主文件。各主文件互相独立，共用排版设置和矢量图，未依赖外部绝对路径。

需要从 Markdown 重新生成源码时，在安装 Pandoc 及 `requirements-artifacts.txt` 中的依赖后，从仓库根目录运行 `python tools/build_documents.py`。这一步只转换文档和矢量图，不运行算法实验。使用已有源码在 Overleaf 编译时无需 Python 或 Pandoc。
