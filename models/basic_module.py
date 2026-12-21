import torch
import torch.nn as nn
import math


class weight_and_initial(nn.Module):
    def __init__(self, input_dim, output_dim, num=1, bias=False):
        super(weight_and_initial, self).__init__()

        if num == 1:
            self.weight = nn.Parameter(torch.empty(input_dim, output_dim))
            if bias is True:
                self.bias = nn.Parameter(torch.empty(1, output_dim))
            else:
                self.bias = None
        else:
            self.weight = nn.Parameter(torch.empty(num, input_dim, output_dim))
            if bias is True:
                self.bias = nn.Parameter(torch.empty(num, 1, output_dim))
            else:
                self.bias = None

        torch.nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if bias is True:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            torch.nn.init.uniform_(self.bias, -bound, bound)

    def forward(self):
        if self.bias is not None:
            return self.weight, self.bias
        return self.weight


class glu(nn.Module):
    def __init__(self, d_model, receptive_length=1, type="linear"):
        super(glu, self).__init__()
        self.d_model = d_model
        self.type = type
        if type == "linear":
            self.fc = nn.Linear(d_model, 2 * d_model)
        if type == "conv":
            self.conv = nn.Conv2d(d_model, 2 * d_model, (1, receptive_length), stride=(1, 1))

    def forward(self, x):
        # (B, T, N, C) @ (C, 2C) = (B, T, N, 2C)
        if self.type == "linear":
            x = self.fc(x)
        if self.type == "conv":
            x = x.permute(0, 3, 2, 1)   # (B, C, N, T)
            x = self.conv(x)            # (B, 2C, N, T)
            x = x.permute(0, 3, 2, 1)   # (B, T, N, 2C)

        # split(B, T, N, 2C) -> (B, T, N, C), (B, T, N, C)
        lhs, rhs = torch.split(x, self.d_model, dim=-1)
        return lhs * torch.sigmoid(rhs)


class feed_forward_network(nn.Module):
    def __init__(self, d_model):
        super(feed_forward_network, self).__init__()
        self.fc1 = nn.Linear(d_model, 2 * d_model)
        self.fc2 = nn.Linear(2 * d_model, d_model)

    def forward(self, x):
        return self.fc2(torch.relu(self.fc1(x)))


class matrix_decomposition(nn.Module):
    """
    低秩分解：返回 A = U @ V^T
    当 num>1 时，U 的形状为 (num, d1, r)，输出为 (num, d1, d2)。
    """
    def __init__(self, d1, d2, r, num=1):
        super(matrix_decomposition, self).__init__()
        self.emb1 = weight_and_initial(d1, r, num)
        self.emb2 = weight_and_initial(d2, r)

    def forward(self):
        # num x d1 x r  @  r x d2  ->  num x d1 x d2
        return torch.matmul(self.emb1(), self.emb2().transpose(0, 1))


class tucker_decomposition(nn.Module):
    def __init__(self, d1, d2, d3, r1, r2, r3, re=False):
        super(tucker_decomposition, self).__init__()
        self.re = re
        self.d2 = d2
        self.d3 = d3
        self.emb1 = nn.Parameter(torch.empty(d1, r1))
        self.emb2 = nn.Parameter(torch.empty(d2, r2))
        self.emb3 = nn.Parameter(torch.empty(d3, r3))
        self.core = nn.Parameter(torch.empty(r1, r2, r3))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        torch.nn.init.kaiming_uniform_(self.emb1, a=math.sqrt(5))
        torch.nn.init.kaiming_uniform_(self.emb2, a=math.sqrt(5))
        torch.nn.init.kaiming_uniform_(self.emb3, a=math.sqrt(5))
        torch.nn.init.kaiming_uniform_(self.core, a=math.sqrt(5))

    def forward(self):
        x = torch.einsum('ax, xyz -> ayz', self.emb1, self.core)
        x = torch.einsum('by, ayz -> abz', self.emb2, x)
        x = torch.einsum('cz, abz -> abc', self.emb3, x)
        if self.re is False:
            return x
        else:
            return x, self.emb1


class position_embedding(nn.Module):
    """
    位置嵌入：可选对节点/时间/星期/步长添加可学习偏置（加法）。
    """
    def __init__(self, num_nodes, num_times, num_days, input_len, d_model, node_pos, time_pos, day_pos, step_pos):
        super(position_embedding, self).__init__()
        self.node_emb = None
        self.time_emb = None
        self.day_emb = None
        self.step_emb = None
        if node_pos:
            self.node_emb = weight_and_initial(num_nodes, d_model)
        if time_pos:
            self.time_emb = weight_and_initial(num_times, d_model)
        if day_pos:
            self.day_emb = weight_and_initial(num_days, d_model)
        if step_pos:
            self.step_emb = weight_and_initial(input_len, d_model)

    def forward(self, x, ti, di):
        if self.node_emb is not None:
            x += self.node_emb().unsqueeze(0).unsqueeze(0)           # (1,1,N,C)
        if self.time_emb is not None:
            x += self.time_emb()[ti].unsqueeze(1).unsqueeze(1)       # (B,1,1,C)
        if self.day_emb is not None:
            x += self.day_emb()[di].unsqueeze(1).unsqueeze(1)        # (B,1,1,C)
        if self.step_emb is not None:
            x += self.step_emb().unsqueeze(0).unsqueeze(2)           # (1,T,1,C)
        return x


# =========================
#  以下为 MoGT/物理约束 辅助组件（新增）
# =========================

class ContextGate(nn.Module):
    """
    上下文门控：将上下文向量 ctx (B, D_ctx) 映射为 K 个模板的权重 pi (B, K)。
    - 支持温度 temperature 控制分布平滑度；
    - 轻量两层 MLP，保持计算开销极小。
    """
    def __init__(self, ctx_dim: int, num_templates: int, hidden: int = 32, temperature: float = 1.0, dropout: float = 0.0, use_layernorm: bool = False):
        super().__init__()
        layers = [nn.Linear(ctx_dim, hidden), nn.ReLU()]
        if dropout > 0.0:
            layers.append(nn.Dropout(dropout))
        layers.append(nn.Linear(hidden, num_templates))
        self.net = nn.Sequential(*layers)
        self.temperature = temperature
        self.ln = nn.LayerNorm(num_templates) if use_layernorm else None

    def forward(self, ctx: torch.Tensor) -> torch.Tensor:
        """
        ctx: (B, D_ctx)  ->  pi: (B, K), softmax 归一化
        """
        logits = self.net(ctx)  # (B, K)
        if self.ln is not None:
            logits = self.ln(logits)
        return torch.softmax(logits / max(self.temperature, 1e-6), dim=-1)


def row_normalize(A: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """行归一化：A / (sum_row + eps)"""
    denom = A.sum(dim=-1, keepdim=True) + eps
    return A / denom


def relu_row_normalize(A: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """非负 + 行归一化"""
    return row_normalize(torch.relu(A), eps)


def apply_mask(A: torch.Tensor, M: torch.Tensor) -> torch.Tensor:
    """物理/拓扑掩码：逐元素相乘"""
    return A * M


def mix_templates(pi: torch.Tensor, A_list: list) -> torch.Tensor:
    """
    将 K 个模板邻接按 pi 混合。
    参数：
      - pi: (B, K)
      - A_list: [A_k]，A_k 形状可为 (N,N)、(B,N,N)、(P,Q)、(B,P,Q)
    返回：A_mix，带 batch 维 (B, ..., ...)
    """
    if not isinstance(A_list, (list, tuple)) or not A_list:
        raise ValueError("Expected at least one graph template")
    if pi.ndim != 2 or pi.size(1) != len(A_list):
        raise ValueError("Expected one weight per template and sample")

    batch = pi.size(0)
    def as_batch(graph):
        if graph.ndim == 2 or (graph.ndim == 3 and graph.size(0) != batch):
            return graph.unsqueeze(0).expand(batch, *graph.shape)
        return graph

    graphs = torch.stack([as_batch(graph) for graph in A_list], dim=1)
    weights = pi.reshape(batch, len(A_list), *([1] * (graphs.ndim - 2)))
    return (weights * graphs).sum(dim=1)
