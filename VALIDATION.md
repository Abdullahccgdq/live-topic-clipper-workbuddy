# WorkBuddy 1.1.0 验证范围

Windows、Python 3.11.9（带 NumPy、openpyxl）、本地 FFmpeg 和 FFprobe。86 项测试通过，无错误、失败或跳过。安装有 NumPy 和 openpyxl 的环境可在包根目录运行 `python -B -m unittest discover -s tests -v`。测试产物保留于 .validation，不打包。

使用真实直播已有的 4221 条转写及既有切点回放 53 步，重建 49 段计划。另从原片实剪两个短样，通过 media 检查，默认没有 SRT。测试未使用 WorkBuddy 客户端或 Hy4 Flash 独立选段，未运行真实 ASR 识别。没有验证模型召回率。首次使用建议用已知话题的小样验证。
