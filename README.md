如何使用深度学习YOLOV8模型训练桥梁结构检测数据集  检测识别  节板连接 平面外加劲肋 支座支座 覆盖板终 桥梁结构检测识别
@[toc]

桥梁结构检测数据集 Gusset Plate - 节板连接
Stiffener - 平面外加劲肋
Bearing - 支座
Cover Plate End - 覆盖板终

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/48636696cc224053837bdf74163a04a8.png)
**数据集描述：**

| 类别             | 英文名称           | 训练集图片数 | 验证集图片数 | 测试集图片数 |
|------------------|--------------------|---------------|---------------|---------------|
| 节板连接         | Gusset Plate       | -             | -             | -             |
| 平面外加劲肋     | Stiffener          | -             | -             | -             |
| 支座             | Bearing            | -             | -             | -             |
| 覆盖板终止       | Cover Plate End    | -             | -             | -             |
| **总计**         |                    | **2865**      | **409**       | **818**       |

模型训练结果：
| 模型   | 数据集类型 | mAP(平均精度均值) |
|--------|------------|-------------------|
| YOLOv8s| 测试集     | 89.3              |

4093张图片组成，并按照8:1:1的比例分配为训练集（2865张）、验证集（409张）和测试集（818张）。
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/6b61b69a0914403aa5a50e7f356da521.png)


1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/2e88d2a13b184667a8870681e2158fc4.png)
 **YOLOv8s** 在 **桥梁结构检测数据集** 上


---

## 🧰 一、环境准备

```bash
# 创建虚拟环境（推荐）
conda create -n bridge_detection python=3.8
conda activate bridge_detection

# 安装依赖
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install ultralytics opencv-python matplotlib pandas tqdm
```

> ✅ 检查是否启用 GPU：
> ```python
> import torch
> print(torch.cuda.is_available())  # 应输出 True
> ```

---

## 📁 二、数据集结构

确保数据集组织如下：

```
bridge_dataset/
├── images/
│   ├── train/      # 2865 张
│   ├── val/        # 409 张
│   └── test/       # 818 张
├── labels/
│   ├── train/
│   ├── val/
│   └── test/
└── data.yaml
```

### `data.yaml` 文件内容

```yaml
train: ./bridge_dataset/images/train
val: ./bridge_dataset/images/val
test: ./bridge_dataset/images/test

nc: 4
names: 
  - Gusset_Plate
  - Stiffener
  - Bearing
  - Cover_Plate_End
```

> ⚠️ 注意：YOLO 不支持空格命名类别，使用下划线 `_` 替代空格。

---

## 🚀 三、训练代码（train.py）

```python
# train.py
from ultralytics import YOLO
import torch

def train_model():
    # 检查设备
    device = 0 if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    # 加载预训练模型（yolov8s 效果好，适合中等数据量）
    model = YOLO('yolov8s.pt')

    # 开始训练
    results = model.train(
        data='bridge_dataset/data.yaml',
        epochs=150,               # 可根据 loss 曲线调整
        imgsz=640,                # 可尝试 640 或 1280（显存允许）
        batch=16,                 # 显存不足可调为 8 或 4
        name='bridge_yolov8s',
        project='runs/detect',
        save=True,
        save_period=10,
        device=device,
        workers=4,
        patience=30,              # 早停：30 轮无提升则停止
        optimizer='AdamW',
        lr0=0.001,                # 初始学习率
        momentum=0.937,
        weight_decay=0.0005,
        hsv_h=0.015,              # 数据增强
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=10.0,
        translate=0.2,
        scale=0.5,
        shear=2.0,
        flipud=0.0,
        fliplr=0.5,
        mosaic=1.0,
        mixup=0.1,
        copy_paste=0.1
    )

    print("✅ 训练完成！")
    return results

if __name__ == '__main__':
    train_model()
```

> ✅ 模型保存路径：`runs/detect/bridge_yolov8s/weights/best.pt`

---

## 🔍 四、推理检测（detect.py）

```python
# detect.py
from ultralytics import YOLO
import cv2

def detect_image(image_path, output_path='output_detection.jpg'):
    # 加载训练好的模型
    model = YOLO('runs/detect/bridge_yolov8s/weights/best.pt')

    # 预测
    results = model.predict(
        source=image_path,
        conf=0.4,                  # 置信度阈值
        iou=0.5,
        save=True,
        project='runs/detect/predict',
        name='result',
        exist_ok=True
    )

    # 提取结果（可选）
    for r in results:
        im = r.plot()  # 绘制边界框和标签
        cv2.imwrite(output_path, im)
        print(f"检测完成，保存至 {output_path}")

        # 打印检测到的目标
        for box in r.boxes:
            cls_name = model.names[int(box.cls)]
            conf = float(box.conf)
            print(f"检测到: {cls_name} (置信度: {conf:.3f})")

    return output_path

if __name__ == '__main__':
    detect_image('test_bridge.jpg')
```

---

## 📊 五、模型评估（evaluate.py）

```python
# evaluate.py
from ultralytics import YOLO

def evaluate_model():
    model = YOLO('runs/detect/bridge_yolov8s/weights/best.pt')

    # 在验证集上评估
    metrics = model.val(
        data='bridge_dataset/data.yaml',
        split='val',           # 也可设为 'test'
        batch=16,
        imgsz=640,
        device=0 if torch.cuda.is_available() else 'cpu',
        save_json=True,        # 保存 COCO 格式结果（用于后期分析）
        conf_thres=0.001,
        iou_thres=0.6
    )

    # 输出关键指标
    print(f"✅ mAP@0.5: {metrics.box.map50:.4f}")
    print(f"✅ mAP@0.5:0.95: {metrics.box.map:.4f}")
    print(f"Precision: {metrics.box.p:.4f}")
    print(f"Recall: {metrics.box.r:.4f}")

    # 输出各类别 AP
    print("\n📊 各类别 AP@0.5:")
    for i, name in enumerate(metrics.names.values()):
        print(f"  {name}: {metrics.box.ap[i]:.4f}")

if __name__ == '__main__':
    evaluate_model()
```

> 🎯 你的结果：`mAP@0.5 = 0.893`，说明模型在桥梁关键部件检测上表现优异！

---

## 🧠 六、模型封装调用（model_utils.py）

```python
# model_utils.py
from ultralytics import YOLO

class BridgeDetector:
    def __init__(self, model_path='runs/detect/bridge_yolov8s/weights/best.pt'):
        self.model = YOLO(model_path)
    
    def predict(self, image_path, conf=0.3):
        results = self.model.predict(source=image_path, conf=conf)
        detections = []
        for r in results:
            for box in r.boxes:
                cls_id = int(box.cls)
                label = self.model.names[cls_id]
                confidence = float(box.conf)
                bbox = box.xyxy[0].cpu().numpy().tolist()  # [x1, y1, x2, y2]
                detections.append({
                    'class': label,
                    'confidence': confidence,
                    'bbox': bbox
                })
        return detections

# 使用示例
if __name__ == '__main__':
    detector = BridgeDetector()
    results = detector.predict('bridge_test.jpg')
    for res in results:
        print(res)
```

---

## 📈 七、训练结果分析（可选）

YOLOv8 自动保存训练日志和图表：

```python
import pandas as pd

# 查看训练指标
df = pd.read_csv('runs/detect/bridge_yolov8s/results.csv')
print(df[['epoch', 'train/box_loss', 'val/box_loss', 'metrics/mAP50']].tail(10))

# 可视化训练曲线（使用 matplotlib）
import matplotlib.pyplot as plt
plt.plot(df['metrics/mAP50'], label='mAP@0.5')
plt.title('Training mAP@0.5')
plt.xlabel('Epoch')
plt.ylabel('mAP')
plt.legend()
plt.savefig('mAP_curve.png')
plt.show()
```

---![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/df282d662a554b76ae25d1aa33d32ad8.png)



## 🚀 十、导出模型（用于部署）

```python
from ultralytics import YOLO

model = YOLO('runs/detect/bridge_yolov8s/weights/best.pt')
model.export(format='onnx', dynamic=True, opset=13)   # ONNX
model.export(format='engine', device=0)               # TensorRT（需安装 TensorRT）
```

---


