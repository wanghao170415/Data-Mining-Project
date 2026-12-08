# Citation-Integrity 课程复现

`RESULTS.md` 汇总任务二的复现与分析实验，以及任务三的实现与验证。`CASES.md` 逐例分析检索和分类。压缩包中的 `run` 保存运行证据，`official` 保存本项目用到的作者公开数据、官方实现和许可证。

## 重算已有结果

解压到同一目录，使用 Python 3.10 或更新版本。下面的命令只需 Python 标准库，在 CPU 上完成，直接读取包内的逐样本结果。

```powershell
$ciNeighbor = (Get-Content -Raw run/scores/dev_selection.json | ConvertFrom-Json).selected
python evaluate.py evaluate --prepared run/prepared --predictions run/predictions --output recomputed --conditions majority monot5_20 $ciNeighbor bm25_20 monot5_5 monot5_10
python evaluate.py select --prepared run/prepared --retrieval run/retrieval --output recomputed
python fusion.py --split dev --prepared run/prepared --predictions run/predictions --output recomputed
python fusion.py --split test --prepared run/prepared --predictions run/predictions --output recomputed
```

上述命令重算测试集汇总、邻句参数选择和双路概率融合。融合的逐样本输出与两组单分支对照分别保存在 `*_fusion_predictions.jsonl` 与 `*_fusion_metrics.json`。逐样本 `id` 由被引文章 ID 和标注文件名组成。句位置为被引文章内从 0 开始的 `sid`，另附作者的段落 `par_id`。在 `run/prepared/*_docs.jsonl` 中可按 `reference` 与 `sid` 查回原句。

## 从原始数据重新推理

本次环境为 Windows、Python 3.10、RTX 5060 Laptop 8 GB、JDK 21、Lucene 9.9.1、torch 2.7.1+cu128、transformers 4.51.3 和 sentencepiece 0.2.0。两套模型采用 FP16 推理，随机种子 20261201。以下命令使用一个独立环境。

```powershell
python -m venv .venv
$ciPython = '.venv/Scripts/python.exe'
& $ciPython -m pip install 'torch==2.7.1' --index-url 'https://download.pytorch.org/whl/cu128'
& $ciPython -m pip install 'transformers==4.51.3' 'sentencepiece==0.2.0' 'numpy==2.2.6'
```

准备以下资产。包内附有数据版本和权重哈希，权重文件从对应发布源获取。

| 参数 | 准备的内容 |
| --- | --- |
| `--official` | 解压后的 `official`，或指定提交的完整仓库。 [Citation-Integrity e9823957](https://github.com/ScienceNLP-Lab/Citation-Integrity/tree/e9823957bb263db9ae402351b76d88ff1a723712) |
| `--java` | JDK 21 的 `bin/java.exe`。 [Microsoft Build of OpenJDK](https://learn.microsoft.com/java/openjdk/download) |
| `--lucene` | 装有 `lucene-core-9.9.1.jar` 和 `lucene-analysis-common-9.9.1.jar` 的目录。 [core](https://repo.maven.apache.org/maven2/org/apache/lucene/lucene-core/9.9.1/) · [analysis-common](https://repo.maven.apache.org/maven2/org/apache/lucene/lucene-analysis-common/9.9.1/) |
| `--monot5` | 指定快照的 `config.json`、`pytorch_model.bin`、`spiece.model`、`tokenizer_config.json` 和 `special_tokens_map.json`。 [MonoT5 模型快照](https://huggingface.co/castorini/monot5-base-med-msmarco/tree/7a4324f2785ab5f1dea00e7a39d6f81f3e2d273f) |
| `--longformer` | 指定快照的 `config.json`、`tokenizer.json`、`merges.txt` 和 `vocab.json`。编码器权重随 MultiVerS 检查点加载。 [Longformer 配置与分词器快照](https://huggingface.co/allenai/longformer-large-4096/tree/b190dd42e462d2dee634d1162c839710079f97ab) |
| `--checkpoint` | `bestModel.ckpt`，5,253,790,961 字节。 [论文作者发布的权重](https://drive.google.com/file/d/1fnNiY_ECuOgDt561S6pmc8hzI4rnjn5Y/view) |

```powershell
& $ciPython -u run_experiments.py --official official --java 'C:/path/to/jdk/bin/java.exe' `
  --lucene assets/lucene --monot5 assets/monot5 --longformer assets/longformer `
  --checkpoint assets/bestModel.ckpt --output rerun --fp16 `
  --rerank-batch-size 64 --classifier-batch-size 8
```

运行脚本按数据预处理、开发集重排、参数选择、测试集重排、测试集分类、评分的顺序执行。处理数据后，检索和分类脚本只读取 `*_inputs.jsonl`、`*_docs.jsonl` 及相应检索结果。评分脚本读取 `*_gold.jsonl`。开发集只用于选择邻句名额和检查运行链路。

## 文件对应关系

| 文件 | 内容 |
| --- | --- |
| `PROTOCOL.md` | 预先固定的复现范围、分析和评估设计 |
| `prepare.py` | 从作者的标注压缩包和公开句子数据建立逐样本输入与金标 |
| `LuceneSentences.java`、`retrieve.py` | 每篇原文建索引、BM25 取前 60 句、用指定的 MonoT5 单步重排 |
| `classify.py` | 加载作者 MultiVerS 权重，复用官方注意力掩码和分类头 |
| `conditions.py` | 候选数分析及同段邻句扩展 |
| `evaluate.py` | 开发集选择、检索与分类评分、按文章分组的配对区间 |
| `run/retrieval` | BM25 与 MonoT5 逐样本候选句编号和分数 |
| `run/predictions` | 每个条件下的逐样本模型输出、证据位置和耗时 |
| `run/scores` | 每个条件下逐样本评估、开发集参数选择和汇总指标 |
| `run/logs` | 可回放的运行命令、模型和设备信息、时间及峰值显存 |
