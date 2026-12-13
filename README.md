# NeRF
AI206 Project

## 基线
/baseline \
复现了 NeRF 论文中的模型架构和训练方法，给出在 TinyNeRF 和 Lego 数据集上的演示 \
参考\
https://github.com/bmild/nerf  \
https://github.com/yenchenlin/nerf-pytorch
## 实验
/experiments \
为提高效率，均采用 TinyNeRF 数据集
### 单个网络
/non_hierarchical \
复现 NeRF 论文中单个网络和 coarse fine 两个网络的对比实验
### 编码
/encoding
测试编码器的作用 \
对比不使用编码 - NeRF 原版的正余弦编码 - 可学习频率的正余弦编码
## 失败的训练
/failedtrain 记录失败的训练。
粗、细两个网络的密度输入全部为负，通过 ReLU 后梯度全部为 0，权重无法更新。\
该训练使用真实场景数据，训练脚本沿用了 NeRF 仓库中合成数据的脚本，没有在 ReLU 前加噪声。按照 NeRF 仓库的 Fern 配置，在 ReLU 前加上标准差为 1 的高斯噪声，可以解决该问题。

在编码器的对比实验中，当完全不使用位置编码，即使使用合成数据，也会出现类似的失败情况。因为当弃用位置编码之后，输入中不再有高频成分，不同点的输出差异小，网络在初始阶段几乎是一个很平滑的函数， density_head 的输出很容易全为负数。\
failed_non_encoding.py 脚本可以较为稳定地复现该失败。
