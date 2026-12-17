# 实验四：全连接神经网络
<div>
    <span style="float: left">学生姓名: 彭艺琼</span>
    <span style="float: right">指导老师: 胡政伟</span>
</div>
<center>学号: 202410315019 </center>
<br>

## 一、实验目的

1. 理解多层感知机（MLP）的基本原理，掌握全连接层、激活函数的作用；
2. 熟练使用PyTorch框架完成数据集加载、网络搭建、前向传播、反向传播与参数更新；
3. 掌握DataLoader、梯度清零、损失计算、优化器迭代、模型评估的标准训练流程；
4. 观察损失函数与分类准确率随训练轮次的变化规律，分析模型的收敛性和分类效果。

## 二、实验环境

- 编程语言：Python 3
- 深度学习框架：PyTorch、torchvision
- 开发工具：Jupyter Notebook
- 运行设备：CPU
- 依赖库：NumPy、Matplotlib
- 数据集：MNIST手写数字数据集

## 三、实验原理

### 3.1 MNIST数据集

MNIST是经典的手写数字识别数据集，包含0~9共10类灰度图像。其中训练集60000张，测试集10000张，图像尺寸为28×28。

为了适配全连接神经网络输入，需要将二维图像展平为784维的一维向量，作为模型的输入。

### 3.2 MLP网络结构

多层感知机（MLP）由全连接层堆叠而成，通过激活函数引入非线性，实现复杂分类任务。

本次实验采用两层全连接网络，结构如下：

**784维输入层 → 128维隐藏层（ReLU激活）→ 10维输出层。**

其中：
- 输入层：接收展平后的784维图像数据；
- 隐藏层：包含128个神经元，使用ReLU激活函数；
- 输出层：包含10个神经元，分别对应数字0~9。

### 3.3 模型训练方法

实验使用随机梯度下降（SGD）优化器，学习率设置为0.01，批次大小为2048。

训练过程中，首先通过前向传播计算预测结果，再利用交叉熵损失函数计算预测值与真实标签之间的误差，随后通过反向传播计算梯度，最后使用优化器更新网络参数。

### 3.4 模型评估方式

每轮训练结束后，将模型切换为评估模式，并关闭梯度计算。

通过测试集计算平均损失和分类准确率，评价模型的识别能力与泛化性能。

## 四、实验代码

本实验使用PyTorch实现MNIST手写数字分类，主要代码如下：

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# 数据集加载
transform = transforms.ToTensor()

train_data = datasets.MNIST(
    root='./data',
    train=True,
    download=True,
    transform=transform
)

test_data = datasets.MNIST(
    root='./data',
    train=False,
    download=True,
    transform=transform
)

train_loader = DataLoader(
    train_data,
    batch_size=2048,
    shuffle=True,
    num_workers=0
)

test_loader = DataLoader(
    test_data,
    batch_size=2048,
    shuffle=False,
    num_workers=0
)

device = torch.device("cpu")

# 定义MLP模型
class MLP(nn.Module):
    def __init__(self):
        super(MLP, self).__init__()
        self.fc1 = nn.Linear(784, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x

model = MLP().to(device)

# 定义损失函数和优化器
criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(
    model.parameters(),
    lr=0.01
)

epochs = 5

train_losses = []
test_losses = []
accuracies = []

# 模型训练
for epoch in range(epochs):

    model.train()
    total_loss = 0

    for x, y in train_loader:
        x = x.to(device)
        y = y.to(device)

        optimizer.zero_grad()

        output = model(x)
        loss = criterion(output, y)

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * x.size(0)

    train_loss = total_loss / len(train_data)

    # 模型测试
    model.eval()
    test_loss = 0
    correct = 0

    with torch.no_grad():
        for x, y in test_loader:
            x = x.to(device)
            y = y.to(device)

            output = model(x)
            loss = criterion(output, y)

            test_loss += loss.item() * x.size(0)

            pred = output.argmax(dim=1)
            correct += (pred == y).sum().item()

    test_loss /= len(test_data)
    accuracy = correct / len(test_data)

    train_losses.append(train_loss)
    test_losses.append(test_loss)
    accuracies.append(accuracy)

    print(
        f"Epoch [{epoch+1}/{epochs}], "
        f"Train Loss: {train_loss:.4f}, "
        f"Test Loss: {test_loss:.4f}, "
        f"Accuracy: {accuracy:.4f}"
    )

# 保存模型
torch.save(
    model.state_dict(),
    'mnist_mlp_checkpoint.pth'
)

print("训练完成！")
```

## 五、实验结果

### 5.1 模型训练结果

本次实验在CPU环境下完成训练，共进行5轮迭代，训练集包含60000张图片，测试集包含10000张图片。

实际运行结果如下：

| 训练轮次 | Train Loss | Test Loss | Accuracy |
|---|---:|---:|---:|
| Epoch 1 | 2.0199 | 1.6506 | 73.39% |
| Epoch 2 | 1.3113 | 0.9997 | 80.37% |
| Epoch 3 | 0.8608 | 0.7148 | 84.65% |
| Epoch 4 | 0.6653 | 0.5825 | 86.46% |
| Epoch 5 | 0.5652 | 0.5087 | 87.62% |

训练完成后，模型成功保存为：

<img width="389" height="158" alt="c07267cac6c1a8b89045cf6b2b0027ff" src="https://github.com/user-attachments/assets/1ed7597b-e0b9-4eb5-ab3b-dd3be286ddfe" />

### 5.2 训练曲线分析

实验成功绘制了训练损失、测试损失以及测试准确率变化曲线。

- <img width="830" height="306" alt="0c92224d058e73cd686a50c20b85f079" src="https://github.com/user-attachments/assets/5aa523d7-c388-4c60-a2bc-d614bc1ced05" />

从训练曲线可以看出：

1. 随着训练轮次增加，训练损失从2.0199下降到0.5652；
2. 测试损失从1.6506下降到0.5087，说明模型在测试集上的预测误差不断减小；
3. 测试准确率从73.39%逐步提升到87.62%；
4. 前期准确率提升较快，后期提升幅度逐渐减小，说明模型正在逐步收敛。

总体来看，模型训练过程正常，损失持续下降，准确率持续提高。

### 5.3 混淆矩阵分析

实验成功生成了MNIST测试集的混淆矩阵。

- <img width="661" height="616" alt="ad26fc5f1837d9603b60a21727a042b9" src="https://github.com/user-attachments/assets/d048ab54-c815-4258-b753-1a712e41ce40" />

混淆矩阵的纵轴表示真实数字类别，横轴表示模型预测的数字类别。对角线上的数值表示分类正确的数量，非对角线上的数值表示分类错误的数量。

从实验结果可以看出：

1. 数字1的识别效果较好，正确识别数量达到1100；
2. 数字0的正确识别数量为951；
3. 数字5的识别相对困难，正确识别数量为660；
4. 部分数字之间存在相似特征，容易发生误分类，例如数字4被识别为9、数字9被识别为4，以及数字5被识别为3。

混淆矩阵的对角线整体较为明显，说明模型已经具备一定的手写数字分类能力。

### 5.4 手写数字预测结果

<img width="827" height="358" alt="0003346fd85b7d73dea7389173bee20c" src="https://github.com/user-attachments/assets/51156216-031b-4a94-8f84-32cb03a2e990" />

实验随机选取测试集中的10张手写数字图片进行预测，并将真实标签与模型预测结果进行对比。

从预测结果图可以看出，大部分数字都被正确识别，图中绿色文字表示预测正确，红色文字表示预测错误。

在展示的10张图片中，出现了一张数字5被错误识别为数字6的情况，其余样本均识别正确。

这说明模型能够识别大多数常见手写数字，但对于笔画形态相似或书写不规范的数字，仍然存在一定的误判情况。

### 5.5 最终实验指标

- 最终训练损失：0.5652
- 最终测试损失：0.5087
- 最终测试准确率：87.62%
- 训练轮数：5轮
- 运行设备：CPU

## 六、结果分析

### 6.1 收敛趋势

随着训练轮次增加，训练损失和测试损失均持续下降，测试准确率逐步上升，说明模型能够从训练数据中学习有效的数字特征，训练过程具有较好的收敛趋势。

### 6.2 模型分类能力

本次实验最终测试准确率达到87.62%，表明采用两层全连接网络能够完成MNIST手写数字的基本分类任务。

其中，部分数字识别效果较好，但数字5、4、9等类别仍然存在一定的混淆现象。

### 6.3 模型结构的局限性

本次实验使用的是全连接神经网络，虽然结构简单、训练流程清晰，但全连接层会将图像展平，无法充分利用图像中像素之间的空间关系。

相比之下，卷积神经网络（CNN）能够提取图像的局部特征和空间信息，因此在手写数字识别任务中通常具有更好的分类表现。

### 6.4 参数设置的影响

本次实验设置学习率为0.01，批次大小为2048，训练轮数为5轮。

从实验结果可以看出，模型在5轮训练后仍然保持损失下降、准确率上升的趋势，说明模型还有进一步优化的空间。

## 七、实验总结

本次实验基于PyTorch框架搭建了多层感知机（MLP），完成了MNIST手写数字分类任务。

实验过程中，掌握了MNIST数据集的加载与预处理方法，理解了全连接神经网络的基本结构，并完整实现了模型的前向传播、损失计算、反向传播和参数更新过程。

通过5轮训练，模型最终在测试集上取得了87.62%的分类准确率。实验还成功绘制了训练损失曲线、测试损失曲线、准确率曲线和混淆矩阵，并完成了手写数字预测展示。

通过本次实验，不仅加深了对多层感知机工作原理的理解，也进一步熟悉了PyTorch深度学习模型的训练和评估流程。同时认识到全连接神经网络在图像空间特征提取方面存在一定局限性，为后续学习和实现卷积神经网络（CNN）打下了基础。
