# 03 自然语言处理

每名学生都须在 GPU 上完成 TextCNN、BiLSTM 和中文 BERT。三者共用 MASSIVE 中文 `full` 的训练 10712 条、验证 1966 条、测试 2912 条和 18 类标签映射。

- TextCNN 提取局部字序特征，BiLSTM 建模前后文。两者的字表均由训练集构建。BERT 使用预训练 WordPiece 分词器并微调编码器和分类头。Transformers v4.55.4 和中文 BERT 权重采用 Apache-2.0。 [Transformers 许可证](https://github.com/huggingface/transformers/blob/v4.55.4/LICENSE) · [中文 BERT 权重](https://huggingface.co/google-bert/bert-base-chinese)
- MASSIVE 1.1 数据为 CC BY 4.0。脚本保留 `zh-CN` 官方分区，归一化后处理重复文本和标签冲突。 [MASSIVE 项目](https://github.com/alexa/massive) · [数据与许可](https://huggingface.co/datasets/AmazonScience/massive)

按[总体资源说明](../总体资源说明.md)配置 CUDA 环境，再进入本项目目录。`--max-len 64` 对轻量模型按字符计数，对 BERT 按含特殊标记的 token 计数。三个模型的训练种子统一为 42。

```bash
python -m dataset.prepare --profile full --seed 42
python -m dataset.fetch_bert
```

## TextCNN

```bash
python -m student.train --arch textcnn --data dataset/prepared/full --device cuda --epochs 6 --batch 64 --max-len 64 --lr 0.001 --seed 42 --out runs/textcnn-full
python -m student.evaluate --data dataset/prepared/full --model runs/textcnn-full/best --device cuda --batch 64 --split val --out runs/textcnn-full-val
python -m student.predict --model runs/textcnn-full/best --device cuda --text "请查一下明天上海的天气"
python -m student.evaluate --data dataset/prepared/full --model runs/textcnn-full/best --device cuda --batch 64 --split test --out runs/textcnn-full-test
```

## BiLSTM

```bash
python -m student.train --arch bilstm --data dataset/prepared/full --device cuda --epochs 6 --batch 64 --max-len 64 --lr 0.001 --seed 42 --out runs/bilstm-full
python -m student.evaluate --data dataset/prepared/full --model runs/bilstm-full/best --device cuda --batch 64 --split val --out runs/bilstm-full-val
python -m student.predict --model runs/bilstm-full/best --device cuda --text "请查一下明天上海的天气"
python -m student.evaluate --data dataset/prepared/full --model runs/bilstm-full/best --device cuda --batch 64 --split test --out runs/bilstm-full-test
```

## 中文 BERT

```bash
python -m student.train --arch bert --data dataset/prepared/full --device cuda --epochs 3 --batch 16 --max-len 64 --lr 0.00002 --seed 42 --out runs/bert-full
python -m student.evaluate --data dataset/prepared/full --model runs/bert-full/best --device cuda --batch 16 --split val --out runs/bert-full-val
python -m student.predict --model runs/bert-full/best --device cuda --text "请查一下明天上海的天气"
python -m student.evaluate --data dataset/prepared/full --model runs/bert-full/best --device cuda --batch 16 --split test --out runs/bert-full-test
```

BERT 权重约 412 MB，可用 `--bert-dir` 指定校验通过的缓存目录。

## 统一评价与代码对照

三个模型均须报告 Accuracy、Macro-F1、混淆矩阵和独立推理。混淆矩阵的行是真实类别，列是预测类别。至少选择一个模型完成代码修改和单变量对照，比较该模型修改前后在同一验证集的结果。按验证结果锁定配置后，再执行上面的测试命令。对选中的修改模型使用相应检查点和新输出目录，避免覆盖基线日志。

`quick` 和 `demo` 可用于环境检查。正式记录使用 `full`。其他批量、长度和训练轮数本轮未验证。

[实践任务](student/实践任务.md) · [Word 实践报告模板](student/实验三_自然语言处理实践报告模板.docx)

## 提交 Word 报告

每人将本实验填写成一份 `实验三_自然语言处理.docx`。将实际记录、可复制的前后代码、日志、评价、推理截图及错误案例写进报告。和另外两份报告一起放在 `学号_姓名.zip` 根目录，原始代码、权重、日志及结果保留在本机供抽查。
