# 不使用位置编码
# 如果严格按照原版 NeRF， 会经常出现梯度消失问题
# 为避免梯度消失，使用 softplus 作为 σ 的激活函数
# mip-NeRF 论文中报告过这个问题，这里参考他的做法
import torch
from torch import nn

# 模型架构
# 论文中的 NeRF 由 8 层 MLP 构成
# 位置的隐藏层维度均为 256，色彩的隐藏层维度为 128
# 第 5 层的输出与 x 的位置编码拼接，再送入第 6 层
HIDDEN_DIM = 256
COLOR_HIDDEN_DIM = 128

class NeRFMLP(nn.Module):
    def __init__(
        self,
        position_dim = 3,
        direction_dim = 3,
        hidden_dim = HIDDEN_DIM,
        color_hidden_dim = COLOR_HIDDEN_DIM,
    ):
        super().__init__()

        self.position_before_skip = nn.Sequential(
            nn.Linear(position_dim, hidden_dim),  # 第 1 层
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),    # 第 2 层
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),    # 第 3 层
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),    # 第 4 层
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),    # 第 5 层
            nn.ReLU(),
        )

        self.position_after_skip = nn.Sequential(
            nn.Linear(position_dim + hidden_dim, hidden_dim),  # 第 6 层
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),                 # 第 7 层
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),                 # 第 8 层
            nn.ReLU(),
        )

        self.density_head = nn.Linear(hidden_dim, 1)
        self.feature_head = nn.Linear(hidden_dim, hidden_dim)

        self.color_head = nn.Sequential(
            nn.Linear(hidden_dim + direction_dim, color_hidden_dim),
            nn.ReLU(),
            nn.Linear(color_hidden_dim, 3),
            nn.Sigmoid(),
        )

    def forward(self, x, d):        
        h = self.position_before_skip(x)
        h = torch.cat((x, h), dim=-1)
        h = self.position_after_skip(h)

        sigma = nn.functional.softplus(self.density_head(h) - 1.0)
        rgb = self.color_head(torch.cat((self.feature_head(h), d), dim=-1))

        return rgb, sigma
