CIFAR-10 图像分类实验

运行环境
Windows PowerShell、64 位 Python 3.12。GPU 训练使用支持 CUDA 的
NVIDIA 显卡及兼容 CUDA 12.6 的驱动。本次实验使用 RTX 4060 Laptop GPU。

1. 安装依赖
   在包含 train_cifar10.py 的目录打开 PowerShell，执行：

   py -3.12 -m venv .venv
   .\.venv\Scripts\python.exe -m pip install numpy==2.3.5
   .\.venv\Scripts\python.exe -m pip install torch==2.7.1+cu126 --index-url https://download.pytorch.org/whl/cu126 --extra-index-url https://pypi.org/simple
   .\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available())"

   最后一条命令输出 True 时，训练脚本会使用 CUDA。否则脚本会使用 CPU。

2. 准备 CIFAR-10 数据集
   把 CIFAR-10 Python 版压缩包放在 data 目录，保持原文件名，无需解压。
   可用以下命令下载并核对文件：

   New-Item -ItemType Directory -Path data -Force
   $url = 'https://dataset.bj.bcebos.com/cifar/cifar-10-python.tar.gz'
   curl.exe -fL $url -o '.\data\cifar-10-python.tar.gz'
   Get-FileHash -Algorithm MD5 '.\data\cifar-10-python.tar.gz'

   正确的 MD5 为 c58f30108f718f92721af3b95e74349a。
   训练脚本读取数据时会再次检查 MD5。

3. 训练并评估
   执行：

   .\.venv\Scripts\python.exe train_cifar10.py --epochs 20 --batch-size 256 --seed 3407 --lr 0.003 --out results_repro

   脚本将原训练集分为 45,000 张训练图像和 5,000 张验证图像。
   基础 CNN 与残差注意力 CNN 各训练 20 轮，各自按最高验证准确率
   保存权重，再用官方 10,000 张测试图像评估。

4. 查看结果
   results_repro/metrics.json           两个模型的验证和测试准确率
   results_repro/*_history.csv          各轮训练与验证损失、准确率和学习率
   results_repro/*_confusion.csv        两个模型的混淆矩阵，行是真实类别
   results_repro/*.pt                   两个模型的最佳验证权重
   results_repro/class_accuracy.csv     所选模型的每类测试准确率
   results_repro/test_predictions.csv   所选模型的逐样本测试结果
   results_repro/error_samples.csv      代表性误分类样本及预测置信度
   results_repro/error_images.npz       对应的原始图像与 Grad-CAM 热图
   results_repro/split_indices.npz      训练和验证集索引
