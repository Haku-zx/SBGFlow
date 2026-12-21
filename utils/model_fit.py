import time
import torch
import numpy as np
from utils.evaluation import (
    masked_mae_np, masked_mape_np, masked_mse_np,
    masked_rmse_np, masked_wmape_np, masked_smape_np,
    masked_msis_np, seasonal_naive_mae
)
from utils.logs import log_string
import random
torch.set_printoptions(threshold=np.inf)


def setup_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # for CPU
    torch.cuda.manual_seed(seed)  # for current GPU
    torch.cuda.manual_seed_all(seed)  # for all GPU
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.enabled = False


def param_init(net, log):
    num_params = 0
    for name, param in net.named_parameters():
        log_string(log, str(param.shape), pnt=False)
        num_params += param.numel()
        print(name, param.shape)
    return num_params


def _to_numpy(t):
    return t.to('cpu').detach().numpy()


def start_testing(
    net, test_loader, best_epoch, num_for_predict, num_of_vertices, t, log,
    use_interval_metrics: bool = False,
    msis_alpha: float = 0.1,
    seasonality_m: int = 288,
    null_val = 0,
):
    """
    返回 tmp_info：长度 = num_for_predict + 1
      - 前 num_for_predict 个元素为各 horizon 的 (MAE, MAPE, RMSE, WMAPE, SMAPE[, MSIS])
      - 最后一个为 overall（默认聚合前 12 步；若步数 <12 则聚合全部）
    兼容模型输出：
      - 仅点预测: mean
      - (mean, q) 或 (mean, lo, hi): 自动计算 MSIS（若 use_interval_metrics=True）
    """
    net.eval()
    with torch.no_grad():
        mean_list = []
        label_list = []
        lo_list, hi_list = [], []

        for idx, (data, label) in enumerate(test_loader):
            data = data.cuda(non_blocking=True)
            label = label.cuda(non_blocking=True)
            time_index = data[..., -1, -1, 1].to(device=data.device, dtype=torch.long, non_blocking=True)
            day_index = data[..., -1, -1, 2].to(device=data.device, dtype=torch.long, non_blocking=True)
            data = data[..., :1]

            out = net(data, time_index, day_index)

            # 标准化成 numpy
            if isinstance(out, (tuple, list)):
                mean_pred = out[0]
                if len(out) >= 3 and isinstance(out[1], torch.Tensor) and isinstance(out[2], torch.Tensor):
                    lo_np = _to_numpy(out[1])
                    hi_np = _to_numpy(out[2])
                elif len(out) >= 2 and isinstance(out[1], torch.Tensor):
                    q = _to_numpy(out[1])  # (B,H,N,Q)
                    if q.ndim == 4 and q.shape[-1] >= 2:
                        lo_np = np.min(q, axis=-1)
                        hi_np = np.max(q, axis=-1)
                    else:
                        lo_np = None; hi_np = None
                else:
                    lo_np = None; hi_np = None
            else:
                mean_pred = out
                lo_np = None; hi_np = None

            mean_list.append(_to_numpy(mean_pred))
            label_list.append(_to_numpy(label))
            if lo_np is not None and hi_np is not None:
                lo_list.append(lo_np)
                hi_list.append(hi_np)

        pres   = np.concatenate(mean_list, axis=0)    # (S,H,N)
        labels = np.concatenate(label_list, axis=0)   # (S,H,N)

        have_interval = (len(lo_list) == len(mean_list) == len(hi_list))
        if have_interval:
            pres_lo = np.concatenate(lo_list, axis=0)
            pres_hi = np.concatenate(hi_list, axis=0)
        else:
            pres_lo = None; pres_hi = None

        # 计算 MSIS 的尺度 s（基于测试集近似）
        s = None
        if use_interval_metrics and have_interval:
            insample = labels.reshape(-1, num_of_vertices)  # (S*H,N)
            m = seasonality_m if insample.shape[0] > seasonality_m else 1
            s = seasonal_naive_mae(insample, m, null_val=null_val)

        tmp_info = []
        for h in range(num_for_predict):
            y = labels[:, h:h + 1, :]
            x = pres[:, h:h + 1, :]

            row = [
                masked_mae_np(y, x, null_val),
                masked_mape_np(y, x, null_val),
                masked_rmse_np(y, x, null_val),
                masked_wmape_np(y, x, null_val),
                masked_smape_np(y, x, null_val),
            ]

            if use_interval_metrics and have_interval and (s is not None and s > 0):
                y_lo = pres_lo[:, h:h + 1, :]
                y_hi = pres_hi[:, h:h + 1, :]
                msis = masked_msis_np(y, y_lo, y_hi, s, alpha=msis_alpha, null_val=null_val)
                row.append(msis)

            tmp_info.append(tuple(row))

        overall_h = min(12, num_for_predict)
        y_all = labels[:, :overall_h, :]
        x_all = pres[:, :overall_h, :]

        row = [
            masked_mae_np(y_all, x_all, null_val),
            masked_mape_np(y_all, x_all, null_val),
            masked_rmse_np(y_all, x_all, null_val),
            masked_wmape_np(y_all, x_all, null_val),
            masked_smape_np(y_all, x_all, null_val),
        ]
        if use_interval_metrics and have_interval and (s is not None and s > 0):
            y_lo = pres_lo[:, :overall_h, :]
            y_hi = pres_hi[:, :overall_h, :]
            msis = masked_msis_np(y_all, y_lo, y_hi, s, alpha=msis_alpha, null_val=null_val)
            row.append(msis)

        tmp_info.append(tuple(row))

        # 日志（带或不带 MSIS）
        last = tmp_info[-1]
        if len(last) == 6:
            mae, mape, rmse, wmape, smape, msis = last
            log_string(
                log,
                'test: best epoch: {}, mae: {:.3f}, mape: {:.3f}, rmse: {:.3f}, wmape: {:.3f}, smape: {:.3f}, msis: {:.3f}, time: {:.3f}s\n'
                .format(best_epoch, mae, mape, rmse, wmape, smape, msis, time.time() - t)
            )
        else:
            mae, mape, rmse, wmape, smape = last
            log_string(
                log,
                'test: best epoch: {}, mae: {:.3f}, mape: {:.3f}, rmse: {:.3f}, wmape: {:.3f}, smape: {:.3f}, time: {:.3f}s\n'
                .format(best_epoch, mae, mape, rmse, wmape, smape, time.time() - t)
            )
    return tmp_info


def _pinball_loss(q_pred: torch.Tensor, y_true: torch.Tensor, taus, reduction='mean'):
    """
    分位数 pinball 损失（q_pred: B x T x N x Q, y_true: B x T x N）
    """
    if q_pred is None:
        return torch.tensor(0.0, device=y_true.device)
    if q_pred.dim() != y_true.dim() + 1:
        return torch.tensor(0.0, device=y_true.device)

    taus = torch.as_tensor(taus, dtype=q_pred.dtype, device=q_pred.device)  # (Q,)
    while taus.dim() < q_pred.dim():
        taus = taus.view(*([1] * (q_pred.dim() - 1)), -1)                  # 1..1 x Q

    e = y_true.unsqueeze(-1) - q_pred                                      # B T N Q
    loss = torch.maximum(taus * e, (taus - 1.0) * e)                        # B T N Q

    if reduction == 'mean':
        return loss.mean()
    elif reduction == 'sum':
        return loss.sum()
    else:
        return loss


def start_training(net, ep, S2D, tdx, optimizer, criterion, mae_criterion,
                   train_loader, training_samples, t, log,
                   alpha_pinball: float = 0.0,
                   beta_monotone: float = 0.0,
                   quantiles = (0.1, 0.5, 0.9)):
    mae = 0
    net.train()
    with torch.enable_grad():
        for idx, (data, label) in enumerate(train_loader):
            data = data.cuda(non_blocking=True)
            label = label.cuda(non_blocking=True)
            time_index = data[..., -1, -1, 1].to(device=data.device, dtype=torch.long, non_blocking=True)
            day_index = data[..., -1, -1, 2].to(device=data.device, dtype=torch.long, non_blocking=True)
            data = data[..., :1]

            out = net(data, time_index, day_index, ep, tdx, S2D)
            # 兼容：点预测 or (mean, q) or (mean, lo, hi)
            if isinstance(out, (tuple, list)):
                mean_pred = out[0]
                q_pred = out[1] if (len(out) >= 2 and isinstance(out[1], torch.Tensor) and out[1].dim() == mean_pred.dim() + 1) else None
            else:
                mean_pred = out
                q_pred = None

            # 点预测损失（Huber/L1）
            loss = criterion(mean_pred, label[:, :tdx])

            # 分位数 pinball（若存在分位数输出且权重>0）
            if (q_pred is not None) and (alpha_pinball > 0.0):
                loss_q = _pinball_loss(q_pred, label[:, :tdx], quantiles, reduction='mean')
                # 单调性约束（q_i <= q_{i+1}）
                if beta_monotone > 0.0 and q_pred.size(-1) >= 2:
                    diffs = q_pred[..., :-1] - q_pred[..., 1:]  # B T N Q-1
                    mono_pen = torch.relu(diffs).mean()
                else:
                    mono_pen = torch.tensor(0.0, device=mean_pred.device)
                loss = loss + alpha_pinball * loss_q + beta_monotone * mono_pen

            mae += mae_criterion(mean_pred, label[:, :tdx]).item() * (mean_pred.shape[0] / training_samples)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    train_time = time.time() - t
    log_string(log, 'training: epoch: {}, mae: {:.3f}, time: {:.3f}s'.format(ep + 1, mae, train_time))
    return net, mae, train_time


def valdiation(net, ep, S2D, tdx, best_epoch, mae_criterion, val_loader,
               val_samples, t, lowest_val_loss, params_filename, log):
    net.eval()
    mae = 0
    with torch.no_grad():
        for idx, (data, label) in enumerate(val_loader):
            data = data.cuda(non_blocking=True)
            label = label.cuda(non_blocking=True)
            time_index = data[..., -1, -1, 1].to(device=data.device, dtype=torch.long, non_blocking=True)
            day_index = data[..., -1, -1, 2].to(device=data.device, dtype=torch.long, non_blocking=True)
            data = data[..., :1]
            out = net(data, time_index, day_index, ep, tdx, S2D)
            mean_pred = out[0] if isinstance(out, (tuple, list)) else out

            mae += mae_criterion(mean_pred, label[:, :tdx]).item() * (mean_pred.shape[0] / val_samples)

        log_string(log, 'validation: epoch: {}, loss: {:.3f}, time: {:.3f}s'.format(
            ep + 1, mae, time.time() - t))

        if mae < lowest_val_loss:
            log_string(log, 'update params...\n')
            best_epoch = ep + 1
            torch.save(net.state_dict(), params_filename)
            lowest_val_loss = mae
    return best_epoch, lowest_val_loss, mae


def training(net, num_of_layers, train_loader, val_loader, test_loader, epochs, training_samples, val_samples,
             learning_rate, wd, predict_length, num_of_vertices, params_filename, log, S2D, EpT,
             # 下面为新增可选项：默认保持与旧版一致（不开启）
             adaptive_n2f: bool = False,
             n2f_patience: int = 3,
             n2f_delta: float = 0.002,
             # 分位数损失
             alpha_pinball: float = 0.0,
             beta_monotone: float = 0.0,
             quantiles = (0.1, 0.5, 0.9),
             # 区间评测
             use_interval_metrics: bool = False,
             msis_alpha: float = 0.1,
             seasonality_m: int = 288,
             null_val = 0):
    """
    以上新增参数都有默认值，旧的 main.py 不改也能跑；若要启用新功能，只需在 main.py 调用处传入这些参数即可。
    """
    criterion = torch.nn.HuberLoss(delta=1)
    mae_criterion = torch.nn.L1Loss(reduction='mean')
    optimizer = torch.optim.Adam(net.parameters(), lr=learning_rate)  # , weight_decay=wd

    lowest_val_loss = 1e6
    info_train, info_val, info_train_time = [], [], []
    best_epoch = 0

    tdx = 0
    no_improve_rounds = 0
    prev_val = None

    for ep in range(epochs):

        # ---------- N2F 解锁策略 ----------
        if adaptive_n2f:
            if ep == 0 and tdx < 1:
                tdx = 1
        else:
            if (ep % EpT == 0) and (tdx < predict_length):
                tdx = tdx + 1
                if tdx != 1:
                    lowest_val_loss = 1e6
                    qs, ks = [], []
                    for layer in range(num_of_layers):
                        qs.append('encoder.st.' + str(layer) + '.ptgcn.sta_adj.weight')
                        ks.append('encoder.st.' + str(layer) + '.ptgcn.sta_adj.weight')

                        qs.append('encoder.st.' + str(layer) + '.ptgcn.t_adjs.weight')
                        ks.append('encoder.st.' + str(layer) + '.ptgcn.t_adjs.weight')

                        qs.append('encoder.st.' + str(layer) + '.ptgcn.d_adjs.weight')
                        ks.append('encoder.st.' + str(layer) + '.ptgcn.d_adjs.weight')

                        for q, k in zip(qs, ks):
                            net.state_dict()[q][tdx - 1: tdx] = net.state_dict()[k][tdx - 2: tdx - 1]

        # ---------- S2D 静->动 初始化 ----------
        if ep == S2D:
            qs, ks = [], []
            for layer in range(num_of_layers):
                qs.append('encoder.st.' + str(layer) + '.psgcn.t_adjs.emb1.weight')
                ks.append('encoder.st.' + str(layer) + '.psgcn.sta_adj.emb1.weight')

                qs.append('encoder.st.' + str(layer) + '.psgcn.t_adjs.emb2.weight')
                ks.append('encoder.st.' + str(layer) + '.psgcn.sta_adj.emb2.weight')

                qs.append('encoder.st.' + str(layer) + '.psgcn.d_adjs.emb1.weight')
                ks.append('encoder.st.' + str(layer) + '.psgcn.sta_adj.emb1.weight')

                qs.append('encoder.st.' + str(layer) + '.psgcn.d_adjs.emb2.weight')
                ks.append('encoder.st.' + str(layer) + '.psgcn.sta_adj.emb2.weight')

                qs.append('encoder.st.' + str(layer) + '.ptgcn.t_adjs.weight')
                ks.append('encoder.st.' + str(layer) + '.ptgcn.sta_adj.weight')

                qs.append('encoder.st.' + str(layer) + '.ptgcn.d_adjs.weight')
                ks.append('encoder.st.' + str(layer) + '.ptgcn.sta_adj.weight')

                for q, k in zip(qs, ks):
                    net.state_dict()[q][:] = net.state_dict()[k]

        if ep == 150:
            optimizer = torch.optim.Adam(net.parameters(), lr=learning_rate * 0.1)  # , weight_decay=wd

        # ---------- 训练 ----------
        tt = time.time()
        net, train_mae, train_time = start_training(
            net, ep, S2D, tdx, optimizer, criterion, mae_criterion,
            train_loader, training_samples, tt, log,
            alpha_pinball=alpha_pinball, beta_monotone=beta_monotone, quantiles=quantiles
        )

        # ---------- 验证 ----------
        best_epoch, lowest_val_loss, val_mae = valdiation(
            net, ep, S2D, tdx, best_epoch, mae_criterion,
            val_loader, val_samples, tt, lowest_val_loss, params_filename, log
        )

        # ---------- 自适应 N2F 的步长解锁判定 ----------
        if adaptive_n2f:
            if prev_val is None:
                prev_val = val_mae
            else:
                rel_improve = (prev_val - val_mae) / max(prev_val, 1e-12)
                if rel_improve < n2f_delta:
                    no_improve_rounds += 1
                else:
                    no_improve_rounds = 0
                prev_val = val_mae

            if (no_improve_rounds >= n2f_patience) and (tdx < predict_length):
                tdx += 1
                lowest_val_loss = 1e6
                qs, ks = [], []
                for layer in range(num_of_layers):
                    qs.append('encoder.st.' + str(layer) + '.ptgcn.sta_adj.weight')
                    ks.append('encoder.st.' + str(layer) + '.ptgcn.sta_adj.weight')

                    qs.append('encoder.st.' + str(layer) + '.ptgcn.t_adjs.weight')
                    ks.append('encoder.st.' + str(layer) + '.ptgcn.t_adjs.weight')

                    qs.append('encoder.st.' + str(layer) + '.ptgcn.d_adjs.weight')
                    ks.append('encoder.st.' + str(layer) + '.ptgcn.d_adjs.weight')

                    for q, k in zip(qs, ks):
                        net.state_dict()[q][tdx - 1: tdx] = net.state_dict()[k][tdx - 2: tdx - 1]
                no_improve_rounds = 0

        info_train.append(train_mae)
        info_val.append(val_mae)
        info_train_time.append(train_time)

    net.load_state_dict(torch.load(params_filename))
    tmp_info = start_testing(
        net, test_loader, best_epoch, predict_length, num_of_vertices, tt, log,
        use_interval_metrics=use_interval_metrics,
        msis_alpha=msis_alpha,
        seasonality_m=seasonality_m,
        null_val=null_val
    )
    return tmp_info, info_train, info_val, info_train_time
