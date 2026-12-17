# 01 目标检测

每名学生在 GPU 上完成 Oxford-IIIT Pet 猫狗头部检测。正式数据只使用 `full`，训练／验证／测试分别为 2569／551／551 张。数据按品种划分，准备脚本检查图像与标签配对以及跨分区图像摘要。

- 模型为 Ultralytics v8.3.203 的 YOLO11n，从官方预训练权重微调。C3k2 与 SPPF 提取特征，特征融合连接不同尺度，检测头预测框与类别，NMS 筛选候选框。 [模型配置](https://github.com/ultralytics/ultralytics/blob/v8.3.203/ultralytics/cfg/models/11/yolo11.yaml) · [源码许可证](https://github.com/ultralytics/ultralytics/blob/v8.3.203/LICENSE) · [软件和模型许可](https://www.ultralytics.com/license)
- Oxford-IIIT Pet 数据页注明 CC BY-SA 4.0，原图权利归各自权利人。脚本默认校验约 812 MB 的 fast.ai 镜像。若已取得官网的 `images.tar.gz` 和 `annotations.tar.gz`，可放到 `dataset/raw/` 后追加 `--pet-source official --offline`。 [Oxford 数据页](https://www.robots.ox.ac.uk/~vgg/data/pets/) · [fast.ai 数据源](https://docs.fast.ai/data.external.html)

## 正式配置与命令

按[总体资源说明](../总体资源说明.md)配置 CUDA 环境，再进入本项目目录。统一使用 imgsz 320、batch 8、12 轮、lr 0.001、seed 42 和 `--device cuda`。

```bash
python -m dataset.prepare --dataset oxford --profile full --seed 42
python -m dataset.fetch_weights
python -m student.train --data dataset/prepared/oxford-full/data.yaml --weights dataset/raw/yolo11n.pt --device cuda --imgsz 320 --batch 8 --epochs 12 --lr 0.001 --seed 42 --out runs/pet-baseline
python -m student.evaluate --data dataset/prepared/oxford-full/data.yaml --weights runs/pet-baseline/weights/best.pt --device cuda --imgsz 320 --batch 8 --split val --out runs/pet-baseline-val
python -m student.predict --weights runs/pet-baseline/weights/best.pt --source dataset/prepared/oxford-full/images/val/Abyssinian_146.jpg --device cuda --imgsz 320 --out runs/pet-image
python -m student.predict --weights runs/pet-baseline/weights/best.pt --source dataset/samples/shapes.avi --device cuda --imgsz 320 --out runs/pet-video
```

随包视频是推理接口检查。可用一段有权使用的猫狗视频观察实际检测。`detections.jsonl` 保存框坐标、类别和置信度，视频输出为 AVI。

## 对照实验与最终测试

实际修改一处代码，例如把一种增强参数变为可配置项。使用新的输出目录，在同一 `full` 验证集比较基线与修改组，只改变声明的变量。记录训练耗时、三项训练 Loss、Precision、Recall、mAP50 和 mAP50-95，并核对误检、漏检案例。

最佳检查点按验证 mAP50-95 保存。锁定方案后用 `--split test` 评价。若选中修改组，把权重和对应评价参数换成该组的值。

```bash
python -m student.evaluate --data dataset/prepared/oxford-full/data.yaml --weights runs/pet-baseline/weights/best.pt --device cuda --imgsz 320 --batch 8 --split test --out runs/pet-final-test
```

## 可选环境检查

COCO8 和合成 demo 只用于环境检查。COCO8 归档含 GPL-3.0 文件，原始图像和标注按 COCO 条款查阅。可用 `python -m dataset.prepare --dataset coco8` 准备四图验证，或用 `python -m dataset.prepare --dataset demo` 生成离线检查样例。其它训练配置本轮未验证。 [COCO8 说明](https://docs.ultralytics.com/datasets/detect/coco8/) · [COCO 条款](https://cocodataset.org/#termsofuse)

[实践任务](student/实践任务.md) · [Word 实践报告模板](student/实验一_目标检测实践报告模板.docx)

## 提交 Word 报告

每人将本实验填写成一份 `实验一_目标检测.docx`。将实际记录、可复制的前后代码、日志、评价、推理截图及错误案例写进报告。和另外两份报告一起放在 `学号_姓名.zip` 根目录，原始代码、权重、日志及结果保留在本机供抽查。
