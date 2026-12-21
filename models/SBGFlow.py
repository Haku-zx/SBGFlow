import torch
import torch.nn as nn

# 兼容相对/绝对导入
try:
    from .basic_module import (
        weight_and_initial, glu, matrix_decomposition,
        ContextGate, mix_templates, relu_row_normalize
    )
except Exception:
    from models.basic_module import (
        weight_and_initial, glu, matrix_decomposition,
        ContextGate, mix_templates, relu_row_normalize
    )


# =============================
# 时间直通流（支持 MoGT）
# =============================
class dynamic_temporal_graph_convolution(nn.Module):
    def __init__(
        self,
        d_model,
        in_num_of_vertices,
        out_num_of_vertices,
        input_length,
        output_length,
        num_of_latents,
        num_of_times,
        num_of_days,
        drop_rate: float = 0.0,
        # --- MoGT 相关 ---
        num_templates: int = 1,
        gate_hidden: int = 32,
        gate_use_time: bool = True,
        gate_use_day: bool = True,
        gate_use_pool: bool = False,
        gate_temperature: float = 1.0,
        normalize_adj: bool = False,
    ):
        super(dynamic_temporal_graph_convolution, self).__init__()
        # Base 模板（保持名字兼容 N2F/S2D 热启动）
        self.sta_adj = weight_and_initial(input_length, output_length)
        self.t_adjs = weight_and_initial(input_length, output_length, num_of_times)
        self.d_adjs = weight_and_initial(input_length, output_length, num_of_days)

        # 其余模板（K-1）
        K_extra = max(0, num_templates - 1)
        self.sta_adj_templates = nn.ModuleList(
            [weight_and_initial(input_length, output_length) for _ in range(K_extra)]
        )
        self.t_adjs_templates = nn.ModuleList(
            [weight_and_initial(input_length, output_length, num_of_times) for _ in range(K_extra)]
        )
        self.d_adjs_templates = nn.ModuleList(
            [weight_and_initial(input_length, output_length, num_of_days) for _ in range(K_extra)]
        )

        # 门控
        self.num_templates = num_templates
        self.gate_use_time = gate_use_time
        self.gate_use_day = gate_use_day
        self.gate_use_pool = gate_use_pool
        self.normalize_adj = normalize_adj

        ctx_dim = 0
        if num_templates > 1:
            if gate_use_time:
                self.time_emb_gate = nn.Embedding(num_of_times, max(2, gate_hidden // 2))
                ctx_dim += self.time_emb_gate.embedding_dim
            if gate_use_day:
                self.day_emb_gate = nn.Embedding(num_of_days, max(2, gate_hidden // 4))
                ctx_dim += self.day_emb_gate.embedding_dim
            if gate_use_pool:
                self.pool_proj = nn.Linear(d_model, max(4, gate_hidden // 2))
                ctx_dim += self.pool_proj.out_features
            self.temporal_gate = ContextGate(
                ctx_dim=ctx_dim if ctx_dim > 0 else 1,
                num_templates=num_templates,
                hidden=gate_hidden,
                temperature=gate_temperature,
            )

        self.glu = glu(d_model)

    def _build_ctx(self, x, ti, di):
        if self.num_templates <= 1:
            return x.new_zeros((x.size(0), 1))
        parts = []
        if self.gate_use_time:
            parts.append(self.time_emb_gate(ti))
        if self.gate_use_day:
            parts.append(self.day_emb_gate(di))
        if self.gate_use_pool:
            pooled = x.mean(dim=(1, 2))           # (B, C)
            parts.append(self.pool_proj(pooled))  # (B, *)
        if len(parts) == 0:
            return x.new_zeros((x.size(0), 1))
        return torch.cat(parts, dim=-1)

    def forward(self, x, ti, di, ep, tdx, S2D):
        """
        x: (B, T_in, N, C)   ->  out: (B, tdx, N, C)
        """
        B = x.size(0)
        # 1) 构图：K 个模板
        A_list = []
        sta_adj = self.sta_adj()
        if ep < S2D:
            A_base = sta_adj  # (P,Q)
        else:
            t_adj = self.t_adjs()[ti]   # (B,P,Q)
            d_adj = self.d_adjs()[di]   # (B,P,Q)
            A_base = (t_adj + d_adj + sta_adj) / 3.0  # (B,P,Q)
        A_list.append(A_base)

        for k in range(len(self.sta_adj_templates)):
            sta_k = self.sta_adj_templates[k]()
            if ep < S2D:
                A_k = sta_k
            else:
                t_k = self.t_adjs_templates[k]()[ti]
                d_k = self.d_adjs_templates[k]()[di]
                A_k = (t_k + d_k + sta_k) / 3.0
            A_list.append(A_k)

        # 2) 门控混合
        if self.num_templates > 1:
            ctx = self._build_ctx(x, ti, di)           # (B, D_ctx)
            pi  = self.temporal_gate(ctx)              # (B, K)
            A   = mix_templates(pi, A_list)            # (B,P,Q)
        else:
            A = A_list[0]
            if A.dim() == 2:
                A = A.unsqueeze(0).expand(B, *A.shape)

        # 3) 规范化（可选）+ 直通外聚合
        if self.normalize_adj:
            A = relu_row_normalize(A)

        A = A[:, :tdx, :]                              # 只取前 tdx 个目标步（N2F）
        x = torch.einsum('bpq, bqnc -> bpnc', A, x)    # (B,tdx,N,C)

        # 4) GLU
        x = self.glu(x)
        return x


# =============================
# 空间直通流（支持 MoGT）
# =============================
class dynamic_spatial_graph_convolution(nn.Module):
    def __init__(
        self,
        d_model,
        in_num_of_vertices,
        out_num_of_vertices,
        input_length,
        output_length,
        num_of_latents,
        num_of_times,
        num_of_days,
        drop_rate: float = 0.8,
        # --- MoGT 相关 ---
        num_templates: int = 1,
        gate_hidden: int = 32,
        gate_use_time: bool = True,
        gate_use_day: bool = True,
        gate_use_pool: bool = False,
        gate_temperature: float = 1.0,
        normalize_adj: bool = False,
    ):
        super(dynamic_spatial_graph_convolution, self).__init__()
        # Base 模板（分解学图）
        self.sta_adj = matrix_decomposition(in_num_of_vertices, out_num_of_vertices, num_of_latents)
        self.t_adjs = matrix_decomposition(in_num_of_vertices, out_num_of_vertices, num_of_latents, num_of_times)
        self.d_adjs = matrix_decomposition(in_num_of_vertices, out_num_of_vertices, num_of_latents, num_of_days)

        # 其余模板（K-1）
        K_extra = max(0, num_templates - 1)
        self.sta_adj_templates = nn.ModuleList(
            [matrix_decomposition(in_num_of_vertices, out_num_of_vertices, num_of_latents) for _ in range(K_extra)]
        )
        self.t_adjs_templates = nn.ModuleList(
            [matrix_decomposition(in_num_of_vertices, out_num_of_vertices, num_of_latents, num_of_times) for _ in range(K_extra)]
        )
        self.d_adjs_templates = nn.ModuleList(
            [matrix_decomposition(in_num_of_vertices, out_num_of_vertices, num_of_latents, num_of_days) for _ in range(K_extra)]
        )

        self.drop = nn.Dropout(drop_rate)
        self.glu  = glu(d_model)

        # 门控
        self.num_templates  = num_templates
        self.gate_use_time  = gate_use_time
        self.gate_use_day   = gate_use_day
        self.gate_use_pool  = gate_use_pool
        self.normalize_adj  = normalize_adj

        ctx_dim = 0
        if num_templates > 1:
            if gate_use_time:
                self.time_emb_gate = nn.Embedding(num_of_times, max(2, gate_hidden // 2))
                ctx_dim += self.time_emb_gate.embedding_dim
            if gate_use_day:
                self.day_emb_gate  = nn.Embedding(num_of_days, max(2, gate_hidden // 4))
                ctx_dim += self.day_emb_gate.embedding_dim
            if gate_use_pool:
                self.pool_proj     = nn.Linear(d_model, max(4, gate_hidden // 2))
                ctx_dim += self.pool_proj.out_features
            self.spatial_gate = ContextGate(
                ctx_dim=ctx_dim if ctx_dim > 0 else 1,
                num_templates=num_templates,
                hidden=gate_hidden,
                temperature=gate_temperature,
            )

    def _build_ctx(self, x, ti, di):
        if self.num_templates <= 1:
            return x.new_zeros((x.size(0), 1))
        parts = []
        if self.gate_use_time:
            parts.append(self.time_emb_gate(ti))
        if self.gate_use_day:
            parts.append(self.day_emb_gate(di))
        if self.gate_use_pool:
            pooled = x.mean(dim=(1, 2))
            parts.append(self.pool_proj(pooled))
        if len(parts) == 0:
            return x.new_zeros((x.size(0), 1))
        return torch.cat(parts, dim=-1)

    def forward(self, x, ti, di, ep, S2D):
        """
        x: (B, T, N, C) -> (B, T, N, C)
        """
        B = x.size(0)

        # 1) 构图：K 个模板
        A_list = []
        sta_adj = self.sta_adj()  # (N,N)
        if ep < S2D:
            A_base = sta_adj
        else:
            t_adj = self.t_adjs()[ti]  # (B,N,N)
            d_adj = self.d_adjs()[di]  # (B,N,N)
            A_base = (t_adj + d_adj + sta_adj) / 3.0
        A_list.append(A_base)

        for k in range(len(self.sta_adj_templates)):
            sta_k = self.sta_adj_templates[k]()
            if ep < S2D:
                A_k = sta_k
            else:
                t_k = self.t_adjs_templates[k]()[ti]
                d_k = self.d_adjs_templates[k]()[di]
                A_k = (t_k + d_k + sta_k) / 3.0
            A_list.append(A_k)

        # 2) 门控混合
        if self.num_templates > 1:
            ctx = self._build_ctx(x, ti, di)
            pi  = self.spatial_gate(ctx)            # (B,K)
            A   = mix_templates(pi, A_list)         # (B,N,N)
        else:
            A = A_list[0]
            if A.dim() == 2:
                A = A.unsqueeze(0).expand(B, *A.shape)

        # 3) 规范化（可选）+ dropout + 直通外聚合
        if self.normalize_adj:
            A = relu_row_normalize(A)
        A = self.drop(A)

        x = torch.einsum('bmn, btnc -> btmc', A, x)  # (B,T,N,C)
        x = self.glu(x)
        return x


# =============================
# 编码器（堆叠 ST 模块）
# =============================
class encoder(nn.Module):
    def __init__(
        self, d_model, in_num_of_vertices, out_num_of_vertices, input_length, output_length,
        num_of_times, num_of_days, num_of_layers, num_of_latents,
        # MoGT 透传
        num_templates: int = 1,
        gate_hidden: int = 32,
        gate_use_time: bool = True,
        gate_use_day: bool = True,
        gate_use_pool: bool = False,
        gate_temperature: float = 1.0,
        normalize_adj: bool = False,
    ):
        super(encoder, self).__init__()
        self.st = nn.ModuleList([
            st_module(
                d_model, in_num_of_vertices, out_num_of_vertices, input_length, output_length,
                num_of_latents, num_of_times, num_of_days,
                num_templates=num_templates, gate_hidden=gate_hidden,
                gate_use_time=gate_use_time, gate_use_day=gate_use_day, gate_use_pool=gate_use_pool,
                gate_temperature=gate_temperature, normalize_adj=normalize_adj
            ) for _ in range(num_of_layers)
        ])

    def forward(self, x, ti, di, ep, tdx, S2D):
        for st in self.st:
            x = st(x, ti, di, ep, tdx, S2D)
        return x


# =============================
# ST 模块（先空间后时间，带 N2F）
# =============================
class st_module(nn.Module):
    def __init__(
        self, d_model, in_num_of_vertices, out_num_of_vertices, input_length, output_length,
        num_of_latents, num_of_times, num_of_days,
        # MoGT 参数
        num_templates: int = 1,
        gate_hidden: int = 32,
        gate_use_time: bool = True,
        gate_use_day: bool = True,
        gate_use_pool: bool = False,
        gate_temperature: float = 1.0,
        normalize_adj: bool = False,
    ):
        super(st_module, self).__init__()
        self.psgcn = dynamic_spatial_graph_convolution(
            d_model, in_num_of_vertices, out_num_of_vertices, input_length, output_length,
            num_of_latents, num_of_times, num_of_days, drop_rate=0.8,
            num_templates=num_templates, gate_hidden=gate_hidden,
            gate_use_time=gate_use_time, gate_use_day=gate_use_day, gate_use_pool=gate_use_pool,
            gate_temperature=gate_temperature, normalize_adj=normalize_adj
        )
        self.ptgcn = dynamic_temporal_graph_convolution(
            d_model, in_num_of_vertices, out_num_of_vertices, input_length, output_length,
            num_of_latents, num_of_times, num_of_days, drop_rate=0.0,
            num_templates=num_templates, gate_hidden=gate_hidden,
            gate_use_time=gate_use_time, gate_use_day=gate_use_day, gate_use_pool=gate_use_pool,
            gate_temperature=gate_temperature, normalize_adj=normalize_adj
        )

    def forward(self, x, ti, di, ep, tdx, S2D):
        # 空间直通 + 残差
        x = self.psgcn(x, ti, di, ep, S2D) + x
        # 时间直通 + 残差（仅前 tdx 步）+ N2F 拼接
        x = torch.cat((self.ptgcn(x, ti, di, ep, tdx, S2D) + x[:, :tdx], x[:, tdx:]), dim=1)
        return x


# =============================
# 整体模型
# =============================
class SBGFlow(nn.Module):
    def __init__(
        self,
        input_length,
        num_of_vertices,
        d_model,
        filter_list,
        use_mask,
        temporal_emb,
        spatial_emb,
        predict_length,
        num_of_features,
        num_of_outputs,
        receptive_length,
        dropout_rate,
        num_of_latents,
        num_of_layers,
        num_of_times=288,
        num_of_days=7,
        drop_rate=0.8,
        # --- 新增：MoGT/规范化/分位数 ---
        mogt_num_templates: int = 1,
        mogt_gate_hidden: int = 32,
        mogt_gate_use_time: bool = True,
        mogt_gate_use_day: bool = True,
        mogt_gate_use_global_pool: bool = False,
        mogt_gate_temperature: float = 1.0,
        normalize_adj: bool = False,
        use_quantiles: bool = False,
        num_quantiles: int = 3,
    ):
        super(SBGFlow, self).__init__()
        self.data_emb = nn.Linear(num_of_features, d_model)

        self.encoder = encoder(
            d_model, num_of_vertices, num_of_vertices, input_length, predict_length,
            num_of_times, num_of_days, num_of_layers, num_of_latents,
            num_templates=mogt_num_templates,
            gate_hidden=mogt_gate_hidden,
            gate_use_time=mogt_gate_use_time,
            gate_use_day=mogt_gate_use_day,
            gate_use_pool=mogt_gate_use_global_pool,
            gate_temperature=mogt_gate_temperature,
            normalize_adj=normalize_adj,
        )
        # 回归头：均值
        self.reg = nn.Linear(d_model, num_of_outputs)
        # 分位数头（可选）
        self.use_quantiles = bool(use_quantiles and num_quantiles and num_quantiles > 0)
        if self.use_quantiles:
            self.reg_q = nn.Linear(d_model, num_quantiles)

    def forward(self, x, ti, di, ep=200, tdx=12, S2D=0):
        x = self.data_emb(x)                               # (B,T_in,N,C)
        x = self.encoder(x, ti, di, ep, tdx, S2D)[:, :tdx] # (B,tdx,N,C)

        mean_pred = self.reg(x).squeeze(-1)                # (B,tdx,N)
        if self.use_quantiles:
            q_pred = self.reg_q(x)                         # (B,tdx,N,Q)
            return mean_pred, q_pred
        return mean_pred
