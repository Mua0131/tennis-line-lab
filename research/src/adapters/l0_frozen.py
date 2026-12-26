"""Unmodified fit_state and fit_contacts from tennis_lab/stereo.py (see configs/phase1.yaml)."""
import numpy as np


def fit_state(matrices, times, uv, gravity=9.81):
    """联合求时间零点三维位置、速度及有效标志，供校时与落点预测共用。"""
    matrices, times, uv = [np.asarray(v, dtype=float) for v in (matrices, times, uv)]
    if (uv.ndim != 4 or uv.shape[-1] != 2 or not len(uv) or
            matrices.shape != (uv.shape[1], 3, 4) or
            times.shape not in (uv.shape[1:3], uv.shape[:3]) or min(uv.shape[1:3]) < 2):
        raise ValueError("请核对机位、时刻和像素观测的维度")
    if not all(np.isfinite(a).all() for a in (matrices, times, uv)):
        raise ValueError("观测、时刻和标定参数须为有限数")
    if not (gravity > 0):
        raise ValueError("重力加速度须为正数")
    # 对每帧的 u,v 各开一行 (P_i - pixel_i * P_3) @ [X(t),1] = 0。
    # 代入 X(t)=X0+V0*t+(0,0,-g*t²/2) 后，六个未知量均为线性项。
    p = matrices[None, :, None, :, :]
    rows = p[..., :2, :] - uv[..., None] * p[..., 2:3, :]
    t = times[..., None]
    a = np.concatenate((rows[..., :3], rows[..., :3] * t[..., None]), axis=-1)
    b = -rows[..., 3] + rows[..., 2] * (0.5 * gravity * t**2)
    a = a.reshape(len(uv), -1, 6)
    b = b.reshape(len(uv), -1)
    # 批量奇异值分解避免求正规方程时放大条件数，剔除秩亏解。
    u, s, vt = np.linalg.svd(a, full_matrices=False)
    ok = s[:, -1] > s[:, 0] * 1e-10
    coeff = np.einsum("nji,nj->ni", u, b) / np.where(ok[:, None], s, 1.0)
    state = np.einsum("nji,nj->ni", vt, coeff)
    return state, ok


def fit_contacts(matrices, times, uv, gravity=9.81, radius=0.0335, horizon=0.15):
    """在各自的采样时刻联合拟合三维抛物线并求下降分支的触地解。

    matrices 的形状为 (相机数,3,4)，times 为 (相机数,帧数) 或
    (轨迹数,相机数,帧数)，单位为秒。
    uv 为 (轨迹数,相机数,帧数,2) 的去畸变球心像素坐标。所有观测均应有效。
    返回各条轨迹的落点 xy（米）、触地时刻（秒）及有效标志。
    """
    if not (radius > 0 and horizon > 0):
        raise ValueError("半径和预测时长须为正数")
    times = np.asarray(times, dtype=float)
    state, ok = fit_state(matrices, times, uv, gravity)
    z, vz = state[:, 2], state[:, 5]
    disc = vz**2 + 2*gravity*(z - radius)
    time = (vz + np.sqrt(np.maximum(0, disc))) / gravity
    last = times.max(axis=(-2, -1))
    ok &= (disc > 0) & (time >= last) & (time <= last+horizon)
    xy = state[:, :2] + state[:, 3:5] * time[:, None]
    xy[~ok] = np.nan
    time[~ok] = np.nan
    return xy, time, ok
