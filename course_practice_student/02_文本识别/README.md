# 基于CRNN-CTC的手写数字串识别

每名学生在 GPU 上完成单行手写数字串识别。CNN 沿图像宽度提取特征序列，BiLSTM 建模上下文，CTC 用整串标签学习对齐。字符集为 0–9，适用亮背景、暗笔画的裁切图像。

- 教学模型沿用现有 PyTorch CRNN-BiLSTM-CTC。上游参考为 MMOCR v1.0.1 的 CRNN 组件和配置。 [MMOCR 项目](https://github.com/open-mmlab/mmocr/tree/v1.0.1) · [Apache-2.0 许可证](https://github.com/open-mmlab/mmocr/blob/v1.0.1/LICENSE)
- MNIST 源文件经过摘要校验，训练、验证和测试使用互斥的字形池。保留 LeCun、Cortes、Burges 的署名。UCI 条目指向原作者页面查阅许可，公开研究材料记录该数据为 CC BY-SA 3.0。 [CVDF 来源](https://github.com/cvdfoundation/mnist) · [UCI 数据条目](https://archive.ics.uci.edu/dataset/683/mnist) · [研究数据许可说明](https://papers.nips.cc/paper_files/paper/2022/file/be53aed1708d5828441087e5c7b97440-Supplemental-Conference.pdf)

## 正式配置与命令

按[总体资源说明](../总体资源说明.md)配置 CUDA 环境，再进入本项目目录。正式分区为 4800／240／240 张。`--profile quick --train-count 4800 --seed 42` 复现固定划分，其中 `quick` 保留已有验证和测试集，训练规模由 `--train-count` 指定。对照实验须沿用同一验证集和测试集。

```bash
python -m dataset.prepare --profile quick --train-count 4800 --seed 42
python -m student.train --data dataset/prepared/quick-train4800 --device cuda --epochs 12 --batch 48 --lr 0.002 --hidden 64 --width 160 --resize pad --seed 42 --out runs/number-baseline
python -m student.evaluate --data dataset/prepared/quick-train4800 --weights runs/number-baseline/best.pt --device cuda --batch 48 --split val --out runs/number-baseline-val
python -m student.predict --weights runs/number-baseline/best.pt --image dataset/prepared/quick-train4800/images/val/00000.png --device cuda
```

## 对照实验与最终测试

实际修改一处预处理、训练参数的配置接口或解码代码，并在固定划分上比较基线与修改组。`pad` 按比例缩放并在右侧补白，宽度超限时缩到目标宽度。数字编码为 1–10，blank 为 0，CTC 有效时间步至少等于标签长度加相邻重复数。可用连续重复数字检查预处理和解码效果。

用 `history.csv` 和 `metrics.json` 记录训练 Loss、验证 CER、整串正确率与训练耗时。用 `predictions.jsonl` 核对含重复数字和其它样本的错误。按验证 CER 选定方案后再测原测试集。下列命令以基线权重为例。

```bash
python -m student.evaluate --data dataset/prepared/quick-train4800 --weights runs/number-baseline/best.pt --device cuda --batch 48 --split test --out runs/number-final-test
```

合成 `demo` 样图可用于接口检查。`--profile full` 的旧训练档和其它参数组合本轮未验证。

[实践任务](student/实践任务.md) · [Word 实践报告模板](student/实验二_文本识别实践报告模板.docx)

## 提交 Word 报告

每人将本实验填写成一份 `实验二_文本识别.docx`。将实际记录、可复制的前后代码、日志、评价、推理截图及错误案例写进报告。和另外两份报告一起放在 `学号_姓名.zip` 根目录，原始代码、权重、日志及结果保留在本机供抽查。
