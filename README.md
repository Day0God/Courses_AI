# 实验三 · CIFAR-10 图像分类

使用 PyTorch 训练并比较基础 CNN 与残差注意力 CNN。原训练集按类别分为 45,000 张训练图像和 5,000 张验证图像，官方测试集含 10,000 张图像。

## 1. 配置环境

在包含 [`train_cifar10.py`](train_cifar10.py) 的目录打开 Windows PowerShell。需要 64 位 Python 3.12。本次实验使用 RTX 4060 Laptop GPU、PyTorch 2.7.1 和 CUDA 12.6。

```powershell
py -3.12 -m venv .venv
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install numpy==2.3.5
& $python -m pip install torch==2.7.1+cu126 --index-url https://download.pytorch.org/whl/cu126 --extra-index-url https://pypi.org/simple
& $python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

最后一条命令显示 `True` 时使用 CUDA，显示 `False` 时脚本使用 CPU。

## 2. 准备数据

将 CIFAR-10 Python 版压缩包放在 `data/cifar-10-python.tar.gz`。训练脚本直接读取压缩包并检查 MD5。

```powershell
New-Item -ItemType Directory -Path data -Force
$url = 'https://dataset.bj.bcebos.com/cifar/cifar-10-python.tar.gz'
curl.exe -fL $url -o '.\data\cifar-10-python.tar.gz'
Get-FileHash -Algorithm MD5 '.\data\cifar-10-python.tar.gz'
```

预期 MD5 为 `c58f30108f718f92721af3b95e74349a`。已有压缩包时直接校验即可。

## 3. 训练并评估

```powershell
$python = '.\.venv\Scripts\python.exe'
& $python .\train_cifar10.py --epochs 20 --batch-size 256 --seed 3407 --lr 0.003 --out results_repro
```

两个模型使用相同的数据划分和训练参数，各训练 20 轮。脚本按最高验证准确率为每个模型保存权重，随后在官方测试集上评估。原实验中基础 CNN 的测试准确率为 **88.90%**，按验证准确率选出的残差注意力 CNN 为 **88.71%**。

## 4. 查看结果

| `results_repro/` 内的文件 | 内容 |
| --- | --- |
| `metrics.json` | 实验配置、模型选择及验证和测试准确率 |
| `*_history.csv` | 每轮训练和验证的损失、准确率及学习率 |
| `*_confusion.csv` | 两个模型的混淆矩阵，行是真实类别，列是预测类别 |
| `*.pt` | 两个模型的最佳验证权重 |
| `class_accuracy.csv`、`test_predictions.csv` | 所选模型的分类准确率和逐样本预测 |
| `error_samples.csv`、`error_images.npz` | 代表性误分类样本、预测置信度、原图及 Grad-CAM 热图 |
| `split_indices.npz` | 训练和验证索引 |
