# V9 本地验证与输入

| 同一协议 | V8 | V9 |
|---|---:|---:|
| k=2，种子 0，40 批 | 0.702870 | 0.706353 |
| 同折检索 | 0.702735 | 0.706252 |
| 独立 | 0.69236 | 0.69385 |
| 另十个种子均值 | 0.696840 | 0.700305 |
| 另十个种子同折检索均值 | 0.697085 | 0.700428 |
| GLM 不可用时 k=2 | 0.64966 | 0.652562 |

主结果用同一 150 个 prompt 的五折。额外种子为 624、771、813、966、1083、1277、1470、1523、1633、1729，各抽 40 次，原始值在 runs/v9/confirm.json。它们复用相同题目。按题配对重抽样，V9 相对 V8 的差值区间为 [−0.00030, 0.00724]，没有校正多轮选型。混合题量和全单条测试见 runs/v9/stress.json。

## 本轮改动

1. 保留原互为最近邻且相似度达到 0.15 的配对。若这些行超过当前批次的 20%，允许相似度达到 0.05 且双方第一与第二近邻相似度均相差超过 0.025 的配对。所有检索只看抽样后当前批次的文本。
2. 将配对词法分类器的系数从 0.4 调到 0.2。GLM 复核结束后对 Kimi 加 0.15。保留 V8 的五候选门控。
3. Gemini 3.7 与 3.8 使用 6,836 条外部语料，训练公开 DeBERTa 末层表示上的二分类头，系数 0.05。按模型 ID 一致、既有过滤规则筛选。来源为 [c0nn1e 的配对样本](https://www.kaggle.com/datasets/c0nn1e/ntl-gemini-37-38-flash-matched-pairs)，经 [Carrot Production Open Pool 版本 22](https://www.kaggle.com/datasets/crtproduction/name-that-llm-open-pool/versions/22) 获取，许可字段 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)。新增分类头以相同许可提供。训练和导出见 v9_gem.py、v9_gemfit.py、make_v9.py。公共编码耗时 33.97 秒，pool3 编码耗时 31.95 秒。

## 筛选记录

单次最高 0.70697 来自 v9_kimi_adisak_replace_0.35，六种子均值 0.702534，低于保留版 0.702938。逐词神经网络、分来源的 Claude/GPT、收窄 GLM 负样本、额外 Kimi 分类器均未稳定改善。按抽样前整折分布校正会额外利用不可见行，已从主表剔除，单独留档 runs/v9/excluded_full_fold.json。抽样后重新校正见 v9_batch_*。诊断文件不作为主成绩。v9_net_*、v9_glm_*、v9_ext_*、v9_component_* 等探索性试验的计时以缓存为起点，外部拟合时间另见 runs/v9/train.log、gem.log、kimi.log 和实验表。

## 离线 Notebook

使用 name_that_llm_v9.ipynb，保持 V8 的完整挂载，新增 upload/ntl-v9-gemini/gem_v9.npz。主路线输入如下。

- 比赛数据、models/deberta-v3-large、upload/ntl-deberta-v2 中 classes.json 与 final、weak_final、weak_v3_final，upload/ntl-svc/svc_final.pkl、runs/deb_large_v3/pool_backbone。
- models/qwen3-8b-4bit、models/qwen3-14b-4bit、upload/ntl-v5-offline-wheels、upload/ntl-v5-q14 的 q14_d8_cap0 与 q14_d16_cap0、upload/ntl-v5-matched、upload/ntl-v6-kimi、upload/ntl-v8-glm、upload/ntl-v9-gemini。
- GLM 原生评分需挂载 v7_result.md 第 2 条中的 25 个分片、ntl-segrun 和依赖库。模型与运行程序的使用权限仍需核实。训练集概率来自 [teddybrown414](https://www.kaggle.com/datasets/teddybrown414/glm53-user-prefix-likelihood-ntl-train)，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。隐藏数据需要现场计算。GLM 阶段异常会记录 V9 fallback 并保留基础预测。未实测 Kaggle T4 隐藏重跑、9 小时限制及私有输入许可。公开备选沿用 MODE=public，不依赖自制头。
- v9_verify.py 用 Notebook 的新增函数和训练集缓存重放五折，主路线和回退均已通过。v9_parquet.py 使用缓存分数对 1、3、4,000 行验证后处理和输出回读，4,000 行该步骤 1.17 秒。未计模型推理。没有对隐藏集提交或测分。
