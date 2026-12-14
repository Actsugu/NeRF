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
我们设计了以下实验以测试编码器的作用：
|实验名称|操作|
|---|---|
|learnable_x|x使用可学习的编码
|learnable_xd|x、d均使用可学习编码|
|non_encoding|x、d均不使用编码|

|实验|fine_PSNR/train (db)|fine_PSNR/test (db)|coarse_PSNR/test (db)|训练耗时 (h)|可训练参数量|
|---|---|---|---|---|---|
|baseline|32.520|30.536|29.462|1.776|1,187,848|
|learnable_x|32.940(+1.30%)|30.548(+0.04%)|29.590(+0.43%)|1.807|1,188,028(+0.00%)|
|learnable_xd|32.944(+1.30%)|30.576(+0.13%)|29.694(+0.79%)|1.807|1,188,100(+0.00%)|
|non_encoding (failed)|/|/|/|/|/|

|实验|fine_PSNR/train (db)|fine_PSNR/test (db)|coarse_PSNR/test (db)|训练耗时 (h)|可训练参数量|
|---|---|---|---|---|---|
|baseline_‌softplus|32.720|30.536|29.462|1.762|1,187,848| 
|non_encoding_softplus|25.392(-22.40%)|26.058(-14.67%)|25.788(-12.47%)|1.718|1,187,848|

## 失败的训练
/failedtrain 记录失败的训练。
粗、细两个网络的密度输入全部为负，通过 ReLU 后梯度全部为 0，权重无法更新。\
该训练使用真实场景数据，训练脚本沿用了 NeRF 仓库中合成数据的脚本，没有在 ReLU 前加噪声。按照 NeRF 仓库的 Fern 配置，在 ReLU 前加上标准差为 1 的高斯噪声，可以解决该问题。

在编码器的对比实验中，当完全不使用位置编码，即使使用合成数据，也会出现类似的失败情况。因为当弃用位置编码之后，输入中不再有高频成分，不同点的输出差异小，网络在初始阶段几乎是一个很平滑的函数， density_head 的输出很容易全为负数。\
failed_non_encoding.py 脚本可以较为稳定地复现该失败。
