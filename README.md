ResNet18网络识别CIFAR100实验

一、实验介绍

CIFAR-100 是一个包含 100 个类别的图像分类数据集，每个类别有 600 张彩色图片。该数据集分为 50,000 张训练图片和 10,000 张测试图片，图片大小均为 32×32。数据集下载地址：可以通过 torchvision.datasets.CIFAR100 自动下载。每个类别均衡分布，类别标签从 0 到 99。使用 ResNet-18 网络对 CIFAR-100 数据集进行分类，并计算测试集上的准确率，评估模型性能。
二、实验目的

·  熟悉 PyTorch 框架的基本使用方法。
·  掌握 ResNet-18 网络结构，并了解迁移学习的基本思想。
·  通过 CIFAR-100 数据集训练 ResNet-18，实现图像分类任务。

三、实验环境

·  硬件：推荐使用带有 GPU 的计算机或服务器以加速训练。
·  软件：Python 3.6 或以上版本；PyTorch 1.8 或以上版本；torchvision；tqdm（用于显示训练进度）

四、实验步骤

4.1 导入所需的库

首先，导入 PyTorch、torchvision 以及辅助的库。

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torchvision.models import resnet18
from tqdm import tqdm

 


4.2 数据预处理和加载

定义数据增强和归一化操作，并加载 CIFAR-100 数据集。数据增强操作可以提高模型的泛化能力。

# 数据预处理
transform = transforms.Compose([
    transforms.RandomCrop(32, padding=4),  # 随机裁剪
    transforms.RandomHorizontalFlip(),     # 随机水平翻转
    transforms.ToTensor(),
    transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761))  # CIFAR-100 的均值和标准差
])

# 加载 CIFAR-100 数据集
trainset = torchvision.datasets.CIFAR100(root='./data', train=True, download=True, transform=transform)
trainloader = torch.utils.data.DataLoader(trainset, batch_size=128, shuffle=True, num_workers=2)

testset = torchvision.datasets.CIFAR100(root='./data', train=False, download=True, transform=transform)
testloader = torch.utils.data.DataLoader(testset, batch_size=100, shuffle=False, num_workers=2)


4.3 定义 ResNet-18 模型

加载预训练的 ResNet-18 模型，并修改最后的全连接层，使其输出层适应 CIFAR-100 的 100 个类别。



4.4 定义损失函数和优化器

使用交叉熵损失函数以及 SGD 优化器，并设置学习率调度器




4.5 训练模型

训练模型时，通过 100 个 epoch 来逐步优化参数，并在每个 epoch 结束后调整学习率。为了观察训练进度，可以使用 tqdm 模块。






4.6 测试模型
在测试集上评估模型的准确率。# creat_new
