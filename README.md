# Name That LLM · 英文文本模型归属识别

给定一段英文，判断它由 18 个候选大语言模型中的哪一个生成。方案组合 DeBERTa 分类器、字符 n-gram SVC 和量化 Qwen3 特征，按 prompt 分组做五折交叉验证。

## 实验结果

| V9 本地评估方式 | Balanced Accuracy |
| --- | ---: |
| 单条独立分类 | 0.69385 |
| 每组抽两条，含双 GLM 复核，40 批均值 | 0.706353 |
| 每组抽两条，关闭 GLM | 0.652562 |

以上均为本地实验。不同评估方式使用的信息不同，详见 [V9 验证记录](v9_result.md)。

## 代码导读

从 [Kaggle 推理 Notebook](name_that_llm_v9.ipynb) 查看离线推理流程。训练与融合示例见 [DeBERTa](train_deberta.py)、[SVC](make_svc.py) 和 [融合评估](blend_eval.py)。

本仓库收录核心实验脚本。运行前需从 [赛事页面](https://www.kaggle.com/competitions/name-that-llm) 获取授权数据，准备模型权重和特征缓存，并按本地环境调整路径。部分实验依赖早期版本产物。
