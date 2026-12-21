# -*- coding:utf-8 -*-
import json
from utils.data_process import load_data, load_adj
from utils.model_fit import setup_seed, training, param_init
from utils.logs import log_string
import numpy as np
import torch
import argparse
import os


parser = argparse.ArgumentParser()
parser.add_argument("--config", type=str, default='config/PEMS07.json', help='configuration file')
parser.add_argument("--seed", type=int, default=0, help="random seed")
parser.add_argument("--gpu", type=str, default='0', help="gpu ID")
parser.add_argument("--dropout_rate", type=float, default=0.80, help="dropout_rate")
parser.add_argument("--missing_rate", type=float, default=0.)
parser.add_argument("--model_name", type=str, default='SBGFlow', help="model_name")
parser.add_argument("--num_of_latents", type=int, default=32, help="num_of_latents")
parser.add_argument("--test", default=False)
parser.add_argument("--num_of_layers", type=int, default=4, help="random seed")
parser.add_argument("--S2L", type=int, default=5, help="epoch per step")
parser.add_argument("--S2D", type=int, default=80, help="switch static to dynamic")
args = parser.parse_args()

config_filename = args.config
with open(config_filename, 'r') as f:
    config = json.loads(f.read())

model_name = args.model_name
data_name = config['data_name']
graph_signal_matrix_filename = config['graph_signal_matrix_filename']
num_of_vertices = config['num_of_vertices']
id_filename = config['id_filename']
batch_size = config['batch_size']
input_length = config['input_length']
d_model = config['d_model']
filters = config['filters']
num_of_times = config['num_of_times']
num_of_days = config['num_of_days']
use_mask = config['use_mask']
temporal_emb = config['temporal_emb']
spatial_emb = config['spatial_emb']
output_length = config['output_length']
num_of_features = config['num_of_features']
num_of_outputs = config['num_of_outputs']
receptive_length = config['receptive_length']
num_of_layers = args.num_of_layers
dropout_rate = args.dropout_rate
num_of_latents = args.num_of_latents
epochs = config['epochs']
learning_rate = config['learning_rate']
weight_decay = config['weight_decay']
missing_rate = args.missing_rate
epoch_per_step = args.S2L
static_to_dynamic = args.S2D

# ---------- 新增：从 config 读取 MoGT / 分位数 / 自适应 N2F / 区间评测 超参（有默认） ----------
mogt_num_templates      = int(config.get('mogt_num_templates', 1))
mogt_gate_hidden        = int(config.get('mogt_gate_hidden', 32))
mogt_gate_use_time      = bool(config.get('mogt_gate_use_time', True))
mogt_gate_use_day       = bool(config.get('mogt_gate_use_day', True))
mogt_gate_use_global    = bool(config.get('mogt_gate_use_global_pool', False))
mogt_gate_temperature   = float(config.get('mogt_gate_temperature', 1.0))
normalize_adj           = bool(config.get('normalize_adj', False))

quantiles_list          = config.get('quantiles', None)
use_quantiles           = bool(quantiles_list)
num_quantiles           = len(quantiles_list) if isinstance(quantiles_list, (list, tuple)) else 0
alpha_pinball           = float(config.get('alpha_pinball', 0.0))
beta_monotone           = float(config.get('beta_monotone', 0.0))

adaptive_n2f            = bool(config.get('adaptive_n2f', False))
n2f_patience            = int(config.get('n2f_patience', 3))
n2f_delta               = float(config.get('n2f_delta', 0.002))

use_interval_metrics    = bool(config.get('use_interval_metrics', False))
msis_alpha              = float(config.get('msis_alpha', 0.1))
seasonality_m           = int(config.get('seasonality_m', 288))

config_name = '_' + model_name + ', layers_' + str(args.num_of_layers) \
              + ', hidden_dim_' + str(num_of_latents) + ', seed_' + str(args.seed)

log = open(config['log_path'] + config_name + '.txt', 'w')
param_file = config['params_filename'] + '_' + config_name

from models.SBGFlow import SBGFlow

log_string(log, 'let us begin! training ' + model_name + ' ○（*￣︶￣*）○\n')
log_string(log, 'param file: {}'.format(param_file))

os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
setup_seed(args.seed)
log_string(log, 'gpu ID: {}, random seed: {}\n'.format(args.gpu, args.seed))

log_string(log, str(json.dumps(config, sort_keys=True, indent=4)), pnt=False)

log_string(log, '*****data loading*****\n')
train_loader, val_loader, test_loader, training_samples, val_samples, test_sample = load_data(
    graph_signal_matrix_filename, num_of_times, num_of_days, batch_size, args.test, log, missing_rate, data_name
)

log_string(log, '*****make model*****\n')
net = SBGFlow(
    input_length, num_of_vertices, d_model, filters, use_mask,
    temporal_emb, spatial_emb, output_length, num_of_features, num_of_outputs, receptive_length, dropout_rate,
    num_of_latents, num_of_layers, num_of_times, num_of_days,
    # ------ 新增：MoGT / 规范化 / 分位数 ------
    mogt_num_templates=mogt_num_templates,
    mogt_gate_hidden=mogt_gate_hidden,
    mogt_gate_use_time=mogt_gate_use_time,
    mogt_gate_use_day=mogt_gate_use_day,
    mogt_gate_use_global_pool=mogt_gate_use_global,
    mogt_gate_temperature=mogt_gate_temperature,
    normalize_adj=normalize_adj,
    use_quantiles=use_quantiles,
    num_quantiles=num_quantiles
).cuda()
num_params = param_init(net, log)
log_string(log, "num of parameters: {}".format(num_params))

log_string(log, '*****start training model*****')
all_info, train_loss, val_loss, train_time = training(
    net, num_of_layers, train_loader, val_loader, test_loader, epochs,
    training_samples, val_samples, learning_rate, weight_decay, output_length,
    num_of_vertices, param_file, log, static_to_dynamic, epoch_per_step,
    # ------ 新增：训练期增强 ------
    adaptive_n2f=adaptive_n2f,
    n2f_patience=n2f_patience,
    n2f_delta=n2f_delta,
    alpha_pinball=alpha_pinball,
    beta_monotone=beta_monotone,
    quantiles=tuple(quantiles_list) if isinstance(quantiles_list, (list, tuple)) else (0.1, 0.5, 0.9),
    # ------ 新增：区间评测 ------
    use_interval_metrics=use_interval_metrics,
    msis_alpha=msis_alpha,
    seasonality_m=seasonality_m,
    null_val=0  # 若你的缺失是 NaN，这里可改为 np.nan
)

log_string(log, '*****loss curve*****')
log_string(log, 'train_loss:\n' + str(train_loss))
log_string(log, 'val_loss:\n' + str(val_loss))
log_string(log, 'train_time:\n' + str(train_time))
log_string(log, '\n')
log_string(log, 'total_train_time:\n' + str(sum(train_time)))

# -------------------------------
# 打印多步预测结果（自适应 3/5/6 指标；带指标名）
# -------------------------------
def fmt_metrics_line(tag: str, metrics_tuple) -> str:
    if len(metrics_tuple) == 6:
        mae, mape, rmse, wmape, smape, msis = metrics_tuple
        return (f'{tag}  MAE {mae:.3f} | MAPE {mape:.3f} | RMSE {rmse:.3f} | '
                f'WMAPE {wmape:.3f} | SMAPE {smape:.3f} | MSIS {msis:.3f}')
    elif len(metrics_tuple) == 5:
        mae, mape, rmse, wmape, smape = metrics_tuple
        return f'{tag}  MAE {mae:.3f} | MAPE {mape:.3f} | RMSE {rmse:.3f} | WMAPE {wmape:.3f} | SMAPE {smape:.3f}'
    elif len(metrics_tuple) == 3:
        mae, mape, rmse = metrics_tuple
        return f'{tag}  MAE {mae:.3f} | MAPE {mape:.3f} | RMSE {rmse:.3f}'
    else:
        return f'{tag}  ' + ' | '.join([f'{v:.3f}' for v in metrics_tuple])

log_string(log, '*****multi step prediction*****')

if len(all_info) >= 1:
    per_step = all_info[:-1]
    overall = all_info[-1]
    for h, metrics in enumerate(per_step, start=1):
        log_string(log, fmt_metrics_line(f'@t{h}', metrics))
    log_string(log, fmt_metrics_line('avg', overall))

log_string(log, 'end!!! ' + model_name
           + ', layers_' + str(args.num_of_layers)
           + ', hidden_dim_' + str(num_of_latents)
           + ', seed_' + str(args.seed))
log.close()
