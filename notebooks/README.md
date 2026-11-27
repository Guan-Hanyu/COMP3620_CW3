# B 的实验笔记本草稿

`NB2_B_analysis_draft.ipynb` 是供全组整合的 B 部分草稿。池化与关键分析代码已在笔记本内展示并执行；它不替代 C 的完整训练代码、D 的最终图表与结论，或 A 主导的其他笔记本。

默认 `QUICK = True`。当前可运行内容包括固定池化示例、合成输入上的分析诊断，以及注明来源的 C 调参表。它没有四条件正式分析缓存，结束时会明确显示该证据缺失。不能将草稿运行通过描述成整项实验完成。

直接在仓库根目录或本目录启动具有项目依赖的笔记本内核即可运行。核心算法来自受测源文件；生成和执行检查脚本分别为 `build_b_draft.py`、`verify_b_draft.py`。执行检查另需笔记本工具依赖，实际结果见 `B_NOTEBOOK_VERIFICATION.json`。

## 正式模型产物到位后

在仓库 `analysis/b_formal_manifest.json` 提供实际缓存和权重映射。文件格式如下；这些路径是格式示意，需要替换成真实文件：

```json
{
  "padding": "mean",
  "data_root": "data",
  "ks": [0, 1, 2, 3, 4, 5, 6, 7, 8],
  "runs": [
    {
      "settings": "results/actual_run.json",
      "checkpoint": "results/actual_model.pt",
      "analysis_report": "analysis/actual_checkpoint_report.json"
    }
  ]
}
```

最终主比较须列出四个条件，每条件至少三个不同种子。普通／抗混叠配对须使用相同种子编号。`padding` 要采用 C／D 确认的协议，示例的 `mean` 不是已确认的最终选择。

快速模式读取 `analysis_report` 中的真实模型评估缓存，拒绝合成演示报告。关闭快速模式时，重跑 B 的完整分析，读取本地测试数据和实际模型权重；数据缺失或清单不存在会报错，不会自动下载或生成替代结果。

关闭快速模式在这份 B 草稿里仅表示完整分析，不包含全组训练。最终整合版仍须接入 C 的训练流程，使全组笔记本满足正式任务书要求。学校干净内核验证仍待进行。
