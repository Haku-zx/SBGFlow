import numpy as np

__all__ = [
    "mask_np",
    "masked_mae_np",
    "masked_mse_np",
    "masked_rmse_np",
    "masked_mape_np",
    "masked_wmape_np",
    "masked_smape_np",
    # interval metrics
    "seasonal_naive_mae",
    "masked_msis_np",
    "masked_msis_from_quantiles_np",
]

# ---------------------------
# Helpers
# ---------------------------

def mask_np(array, null_val=np.nan):
    """
    返回有效位置的掩码：
      - 若 null_val 为 NaN，则有效 := ~np.isnan(array)
      - 否则            有效 := array != null_val
    输出为 float32 的 0/1 掩码。
    """
    if isinstance(null_val, float) and np.isnan(null_val):
        mask = ~np.isnan(array)
    else:
        mask = np.not_equal(array, null_val)
    return mask.astype("float32")


def _normalize_mask(mask: np.ndarray) -> np.ndarray:
    """
    将掩码按其均值归一（常见实现），避免有效样本过少时权重偏置。
    当 mask 全 0 时，直接返回全 0，避免除零。
    """
    m = mask.astype("float32")
    m_mean = m.mean()
    if m_mean <= 0.0:
        return m  # 全 0，不做归一
    return m / m_mean


def _safe_div(num: np.ndarray, den: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """逐元素安全除法，避免除零。"""
    return num / (np.abs(den) + eps)


# ---------------------------
# Point-forecast metrics
# ---------------------------

def masked_mae_np(y_true, y_pred, null_val=np.nan):
    """MAE"""
    mask = _normalize_mask(mask_np(y_true, null_val))
    mae = np.abs(y_true - y_pred)
    return np.mean(np.nan_to_num(mask * mae))


def masked_mse_np(y_true, y_pred, null_val=np.nan):
    """MSE"""
    mask = _normalize_mask(mask_np(y_true, null_val))
    mse = (y_true - y_pred) ** 2
    return np.mean(np.nan_to_num(mask * mse))


def masked_rmse_np(y_true, y_pred, null_val=np.nan):
    """RMSE"""
    return np.sqrt(masked_mse_np(y_true, y_pred, null_val))


def masked_mape_np(y_true, y_pred, null_val=np.nan, eps: float = 1e-8):
    """MAPE（%）"""
    with np.errstate(divide="ignore", invalid="ignore"):
        mask = _normalize_mask(mask_np(y_true, null_val))
        mape = _safe_div(np.abs(y_pred - y_true), y_true, eps)
        mape = np.nan_to_num(mask * mape)
        return np.mean(mape) * 100.0


def masked_wmape_np(y_true, y_pred, null_val=np.nan, eps: float = 1e-8):
    """WMAPE（%）= sum(|e|)/sum(|y|)*100"""
    mask = mask_np(y_true, null_val).astype(bool)
    abs_err_sum = np.abs(y_true - y_pred)[mask].sum()
    abs_true_sum = np.abs(y_true)[mask].sum() + eps
    return (abs_err_sum / abs_true_sum) * 100.0


def masked_smape_np(y_true, y_pred, null_val=np.nan, eps: float = 1e-8):
    """SMAPE（%）"""
    with np.errstate(divide="ignore", invalid="ignore"):
        mask = _normalize_mask(mask_np(y_true, null_val))
        num = 2.0 * np.abs(y_pred - y_true)
        den = np.abs(y_true) + np.abs(y_pred) + eps
        smape = np.nan_to_num(mask * (num / den))
        return np.mean(smape) * 100.0


# ---------------------------
# Interval-forecast metric: MSIS
# ---------------------------

def seasonal_naive_mae(insample: np.ndarray, m: int, null_val=np.nan, eps: float = 1e-8) -> float:
    """
    计算季节周期为 m 的朴素法 MAE 标尺：
      s = mean( |Y_t - Y_{t-m}| ), t = m..T-1
    insample: 时间维在第 0 维（T, ...）；允许多节点/多特征，自动摊平。
    """
    if insample.shape[0] <= m:
        # 不足以按 m 计算，退化为相邻差分（m=1）
        m = 1
        if insample.shape[0] <= 1:
            return eps

    y_t  = insample[m:]
    y_tm = insample[:-m]

    valid = mask_np(y_t, null_val).astype(bool) & mask_np(y_tm, null_val).astype(bool)
    if not np.any(valid):
        return eps
    diff = np.abs(y_t - y_tm)
    return float(diff[valid].mean() + eps)


def masked_msis_np(
    y_true: np.ndarray,
    y_lower: np.ndarray,
    y_upper: np.ndarray,
    seasonal_mae_scalar: float,
    alpha: float = 0.1,
    null_val=np.nan,
) -> float:
    """
    MSIS（Mean Scaled Interval Score）
    对每个时刻 t：IS_α =
        (U_t - L_t)
      + (2/α)*(L_t - y_t)*1{y_t < L_t}
      + (2/α)*(y_t - U_t)*1{y_t > U_t}
    MSIS = mean(IS_α) / s，其中 s 为 seasonal_naive_mae 给出的标尺。
    """
    if seasonal_mae_scalar <= 0 or np.isnan(seasonal_mae_scalar):
        return 0.0

    valid = mask_np(y_true, null_val).astype(bool)
    valid &= ~np.isnan(y_lower)
    valid &= ~np.isnan(y_upper)
    if not np.any(valid):
        return 0.0

    y = y_true[valid]
    L = y_lower[valid]
    U = y_upper[valid]

    width = U - L
    under = (L - y) * (y < L)
    over  = (y - U) * (y > U)

    is_alpha = width + (2.0 / alpha) * under + (2.0 / alpha) * over
    return float(is_alpha.mean() / seasonal_mae_scalar)


def masked_msis_from_quantiles_np(
    y_true: np.ndarray,
    q_lo: np.ndarray,
    q_hi: np.ndarray,
    seasonal_mae_scalar: float,
    alpha: float = 0.1,
    null_val=np.nan,
) -> float:
    """若模型直接输出分位数（q_{α/2}, q_{1-α/2}），可用该函数计算 MSIS。"""
    return masked_msis_np(y_true, q_lo, q_hi, seasonal_mae_scalar, alpha, null_val)
