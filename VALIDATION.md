# WorkBuddy 1.1.3 验证范围

Windows、Python 3.11.9（带 NumPy、openpyxl）、本地 FFmpeg 和 FFprobe。87 项测试通过，无错误、失败或跳过。安装有 NumPy 和 openpyxl 的环境可在包根目录运行 `python -B -m unittest discover -s tests -v`。测试产物保留于 .validation，不打包。

1.1.1 修复 SKILL.md 重复段落并补跨设备提示。1.1.2 修复 XLSX 话题表读取：跳过表头前的空行，话题标题为空时回退为内容文本（对应原表“开始/结束/时长/话题/内容”布局与 3 行空标题），并新增 1 项测试；前置规则改为向前回溯到相关内容真正开端，20 秒仅为默认检查窗口。已用原表 `素材/原素材/1.xlsx` 实测读出 45 题，标题与既有规范化结果一致。

## 干净目录（模拟另一台设备）实测

从发布 ZIP 解压到含中文和空格的独立目录，工作目录只放相对路径 job、中文表头 CSV 话题表、SRT 字幕；用系统 Python 3.13.14（无 numpy、openpyxl、faster_whisper），ffmpeg/ffprobe 通过 PATH 查找：

- `doctor` 通过；`prepare` 用 CSV 话题与 SRT 转写成功（45 题、8 分段、run_id 1a996e3488da）；
- 53 步 scan 全部通过，生成 49 段计划；
- 默认导出 49 MOV + 45 说明，`check --mode media` 通过；与 `A22-C1360-01` 交付相比文件清单一致（少 49 个 SRT，属默认不产字幕）、45 份说明逐字节一致、抽样 6 个 MOV 的 SHA-256 一致；导出中途终止后重跑同一 job 可续跑完成（115.7 秒，全新导出 142.5 秒）；
- 顶层 `"subtitles": true` 时导出 49 MOV + 49 SRT + 45 说明，`check --mode media` 通过，文件清单与 A22 交付 143 个文件完全一致；SRT 仅边界条目的截断方式不同（5/49 逐字节一致，其余仅末条文本长度不同），说明文件逐字节一致。

使用真实直播已有的 4221 条转写及既有切点回放 53 步。另从原片实剪短样，通过 media 检查。测试未使用 WorkBuddy 客户端或 Hy4 Flash 独立选段，未运行真实 ASR 识别，未在第二台物理设备上执行；干净目录测试仍在本机、共用同一 FFmpeg 与素材路径。没有验证模型召回率。首次使用建议用已知话题的小样验证。
