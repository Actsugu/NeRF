# NeRF
AI206 Project

## 基线
/baseline \
复现了 NeRF 论文中的模型架构和训练方法，给出在 TinyNeRF 和 Lego 数据集上的演示 \
参考\
https://github.com/bmild/nerf  \
https://github.com/yenchenlin/nerf-pytorch \

TinyNeRF 基线\
按照论文和官方实现的默认配置，每步 2048 条射线，训练 40000 步。模型在 30000 步后基本稳定，PSNR 取 30000-40000 步的平均值。训练耗时取训练 40000 步的总用时，只有单次数据。
||fine_PSNR/train (db)|fine_PSNR/test (db)|coarse_PSNR/test (db)|训练耗时 (h)|可训练参数量|
|---|---|---|---|---|---|
|baseline|32.520|30.536|29.462|1.776|1,187,848|

## 实验
/experiments \
为提高效率，均采用 TinyNeRF 数据集

### 单个网络
/non_hierarchical \
复现 NeRF 论文中单个网络和 coarse fine 两个网络的对比实验

### 编码
/encoding

#### 实验设计
根据 NeRF 论文第 5.1 节，使用频率编码是为了让 MLP 更容易拟合颜色和几何中快速变化的细节。
我们在此复现实验的基础上，进一步设计了以下实验以验证 NeRFMLP 中坐标傅里叶特征编码的作用。 \
可学习傅里叶频率编码参考 Learnable Fourier Features (Li et al. 2021)
|实验名称|操作|
|---|---|
|learnable_x|x使用可学习频率编码|
|learnable_xd|x、d均使用可学习频率编码|
|non_encoding|x、d均不使用频率编码|

#### 实验结果与分析
| 实验 | fine_PSNR/train (dB) | coarse_PSNR/test (dB) | fine_PSNR/test (dB) | 训练耗时 (h) | 可训练参数量 |
|---|---:|---:|---:|---:|---:|
| baseline | 32.520 | 29.462 | 30.536 | 1.776 | 1,187,848 |
| learnable_x | 32.940 (+0.420) | 29.590 (+0.128) | 30.548 (+0.012) | 1.807 | 1,188,028 (+0.02%) |
| learnable_xd | 32.944 (+0.424) | 29.694 (+0.232) | 30.576 (+0.040) | 1.807 | 1,188,100 (+0.02%) |
| non_encoding (failed) | — | — | — | — | — |

可学习傅里叶频率编码可以给 NeRF 带来较小的提升，而它的代价（耗时和参数量增加）是可以忽略的。因此，为原版 NeRF 加入可学习傅里叶频率编码是有益的改善。 \
去掉频率编码会导致原版 NeRF 的出现可以被稳定地复现训练失败，该失败由梯度消失导致。密度输入全部为负，通过 ReLU 后梯度全部为 0，权重无法更新。

| 实验 | fine_PSNR/train (dB) | coarse_PSNR/test (dB) | fine_PSNR/test (dB) | 训练耗时 (h) | 可训练参数量 |
|---|---:|---:|---:|---:|---:|
| baseline_softplus | 32.720 | 29.462 | 30.536 | 1.762 | 1,187,848 |
| non_encoding_softplus | 25.392 (−7.328) | 25.788 (−3.674) | 26.058 (−4.478) | 1.718 | 1,124,104 (-5.37%) |


## 失败的训练
/failedtrain 记录失败的训练。
粗、细两个网络的密度输入全部为负，通过 ReLU 后梯度全部为 0，权重无法更新。\
该训练使用真实场景数据，训练脚本沿用了 NeRF 仓库中合成数据的脚本，没有在 ReLU 前加噪声。按照 NeRF 仓库的 Fern 配置，在 ReLU 前加上标准差为 1 的高斯噪声，可以解决该问题。
