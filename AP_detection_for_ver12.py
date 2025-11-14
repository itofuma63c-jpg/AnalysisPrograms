#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Sep 16 07:10:32 2025

@author: macuser
"""
import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Dict, Any, List, Tuple, Optional


@dataclass
class APDetectParams:
    fps: Optional[float] = None          # サンプリング周波数[Hz]（Noneなら推定）
    invert_for_asap: bool = True        # ASAP用に符号反転するか
    baseline_win_s: float = 1.5         # F0ロバスト推定の因果ロールング窓[s]
    baseline_quantile: float = 0.2      # F0推定の分位点（0.1〜0.3推奨）
    smooth_win_s: float = 0.020         # 軽量平滑（移動平均）窓[s]
    deriv_win: int = 1                  # 1次差分の幅（1:隣接）
    thr_k: float = 4.0                  # MADベースZのしきい（3.5〜6推奨）
    refractory_ms: float = 12.5         # 不応期[ms]（200 Hzなら≒3サンプル）
    peak_search_ms: float = 10.0        # 候補±この範囲でピーク再探索
    pre_ms: float = 15.0                # 特徴量用：ピーク前ウィンドウ
    post_ms: float = 15.0               # 特徴量用：ピーク後ウィンドウ
    amp_min: float = 0.05               # ΔF/F0の最小振幅（0.05〜0.15）
    min_snr: float = 3.0                # 振幅 / ローカルノイズSD の最小SNR
    artifact_global_frac: float = 0.9   # 全ROI同時変化等のアーチファクト除外用（単系列なら未使用）
    use_parabolic_refine: bool = True   # パラボラ補間でピーク時刻をサブフレーム補正

def _rolling_quantile_causal(x: np.ndarray, win: int, q: float) -> np.ndarray:
    # シンプルで高速な近似：移動中央値→線形補間＋分位数近似
    # 厳密なローリング分位数はコストが高いので、ここでは
    # 低分位点の近似として「移動中央値 - α*局所MAD」を使用
    win = max(win, 3)
    med = pd.Series(x).rolling(win, min_periods=3).median().to_numpy()#窓ごと(win)の中央値を計算
    # 因果にするため先頭補完
    med[:win] = med[win]
    # ローカルMAD（近似）
    abs_dev = np.abs(x - med)
    mad = pd.Series(abs_dev).rolling(win, min_periods=3).median().to_numpy()
    mad[:win] = mad[win]
    # 分位点近似（q<0.5で中央値より低い側へ）
    alpha = (0.5 - q) / 0.5  # q=0.2 → α=0.6
    q_est = med - alpha * 1.4826 * mad
    return q_est


def _moving_average_causal(x: np.ndarray, win: int) -> np.ndarray:
    if win <= 1:
        return x.copy()
    c = np.cumsum(np.insert(x, 0, 0.0))
    out = (c[win:] - c[:-win]) / win
    # 因果にするため、先頭をpad
    head = np.repeat(out[0], win - 1)
    return np.concatenate([head, out])

def detect_spikes_improved(series: pd.Series, params: APDetectParams = APDetectParams()) -> Dict[str, Any]:
    """
    入力:
      series.index: 時間[s]（等間隔推奨）
      series.values: 輝度（ASAP: 脱分極で暗くなる）
    出力:
      dict: spike_times, spike_count, firing_rate_hz, peaks_idx, features(dict), quality(dict)
    """
    t = np.asarray(series.index, dtype=float)#numpy配列に変換
    y = np.asarray(series.values, dtype=float)

    # fs / dt の確定
    if params.fps is None:
        dt = float(np.median(np.diff(t)))
        if not np.isfinite(dt) or dt <= 0:
            dt = 0.005  # 200 Hz fallback
        fps = 1.0 / dt
    else:
        fps = float(params.fps)
        dt = 1.0 / fps

    x = -y if params.invert_for_asap else y  # signalを負の値に変換

    # ロバストF0（因果ローリング分位）
    base_win = max(3, int(round(params.baseline_win_s * fps)))
    f0 = _rolling_quantile_causal(x, base_win, params.baseline_quantile)
    # ΔF/F0
    eps = np.nanmedian(f0[np.isfinite(f0)]) * 1e-6 + 1e-9
    dff = (x - f0) / np.clip(f0, eps, None)

    # 軽量平滑（因果移動平均）
    s_win = max(1, int(round(params.smooth_win_s * fps)))
    dff_s = _moving_average_causal(dff, s_win)

    # 1次差分
    k = max(1, int(params.deriv_win))
    d1 = (dff_s[k:] - dff_s[:-k]) / (k * dt)
    t_d1 = t[k:]  # d1の時間軸

    # ノイズ適応しきい（MAD）
    # 外れ値の影響を抑えるため分位でクリップ
    lo, hi = np.nanpercentile(d1, [5, 95])
    d1_clip = d1[(d1 >= lo) & (d1 <= hi)]
    sigma = _mad(d1_clip) if d1_clip.size else _mad(d1)
    mu = np.nanmedian(d1_clip) if d1_clip.size else np.nanmedian(d1)
    thr = mu + params.thr_k * sigma

    # 候補
    cand = np.where(d1 > thr)[0]
    if cand.size == 0:
        return {"spike_times": [], "spike_count": 0, "firing_rate_hz": 0.0,
                "peaks_idx": [], "features": {}, "quality": {
                    "thr": thr, "sigma_d1": sigma, "mu_d1": mu
                }}

    # 不応期マージ
    refr_smp = max(1, int(round(params.refractory_ms / 1000.0 * fs)))
    keep: List[int] = []
    last = -10**9
    # 候補の中で d1 が最大の点を優先して残す（同一窓では最大だけ残る）
    cand_sorted = cand[np.argsort(d1[cand])[::-1]]
    taken = np.zeros_like(d1, dtype=bool)
    for i in cand_sorted:
        if np.any(taken[max(0, i-refr_smp): i+refr_smp+1]):
            continue
        keep.append(i)
        taken[i] = True
    keep = np.array(sorted(keep), dtype=int)

    # ピーク再探索（±peak_search_ms の範囲で dff_s の最大値）
    span = max(1, int(round(params.peak_search_ms / 1000.0 * fs)))
    peaks_idx: List[int] = []
    for i in keep:
        center = i + k   # d1はk遅れるので戻す
        s = max(0, center - span)
        e = min(len(dff_s) - 1, center + span)
        if e <= s:
            continue
        loc = s + int(np.argmax(dff_s[s:e+1]))
        peaks_idx.append(loc)

    if not peaks_idx:
        return {"spike_times": [], "spike_count": 0, "firing_rate_hz": 0.0,
                "peaks_idx": [], "features": {}, "quality": {
                    "thr": thr, "sigma_d1": sigma, "mu_d1": mu
                }}

    peaks_idx = np.array(sorted(set(peaks_idx)), dtype=int)

    # サブフレーム補正（任意）
    sub_shift = np.zeros_like(peaks_idx, dtype=float)
    peak_vals = dff_s[peaks_idx].astype(float)
    if params.use_parabolic_refine:
        for j, pi in enumerate(peaks_idx):
            delta, pv = _parabolic_subsample(dff_s, pi)
            sub_shift[j] = delta
            peak_vals[j] = pv

    # 特徴量と品質指標
    pre_n = max(1, int(round(params.pre_ms / 1000.0 * fs)))
    post_n = max(1, int(round(params.post_ms / 1000.0 * fs)))

    amps: List[float] = []
    rises: List[float] = []
    falls: List[float] = []
    snrs: List[float] = []
    times: List[float] = []

    for j, pi in enumerate(peaks_idx):
        s = max(0, pi - pre_n)
        e = min(len(dff_s) - 1, pi + post_n)
        seg = dff_s[s:e+1]
        tt = t[s:e+1]
        if seg.size < 3:
            continue

        # ベースライン（ピーク前ロバスト平均）
        pre_seg = dff_s[max(0, pi - pre_n):pi+1]
        if pre_seg.size < 3:
            b0 = np.nanmedian(dff_s[:pi+1])
        else:
            # preの下位分位（肩の影響を避ける）
            b0 = np.nanpercentile(pre_seg, 25)

        amp = peak_vals[j] - b0

        # ローカルノイズ（pre区間のSD/MAD）
        pre_noise = pre_seg - np.nanmedian(pre_seg) if pre_seg.size >= 5 else pre_seg
        noise_sd = np.nanstd(pre_noise) if np.isfinite(pre_noise).any() else (sigma * dt)
        snr = amp / (noise_sd + 1e-12)

        # 立ち上がり速度（直前10 ms程度を線形回帰）
        w_r = max(2, int(round(0.010 * fs)))
        i0 = max(s, pi - w_r)
        Xr = tt[i0:pi+1] - tt[i0]
        yr = dff_s[i0:pi+1] - dff_s[i0]
        if Xr.size >= 3:
            A = np.vstack([Xr, np.ones_like(Xr)]).T
            slope_r, _ = np.linalg.lstsq(A, yr, rcond=None)[0]
        else:
            slope_r = np.nan

        # 立ち下がり速度（直後10 ms程度を線形回帰）
        w_f = max(2, int(round(0.010 * fs)))
        i1 = min(e, pi + w_f)
        Xf = tt[pi:i1+1] - tt[pi]
        yf = dff_s[pi:i1+1] - dff_s[pi]
        if Xf.size >= 3:
            A = np.vstack([Xf, np.ones_like(Xf)]).T
            slope_f, _ = np.linalg.lstsq(A, yf, rcond=None)[0]
        else:
            slope_f = np.nan

        amps.append(float(amp))
        rises.append(float(slope_r))
        falls.append(float(slope_f))
        times.append(float(t[pi] + sub_shift[j] * dt))
        snrs.append(float(snr))

    amps = np.asarray(amps)
    rises = np.asarray(rises)
    falls = np.asarray(falls)
    snrs = np.asarray(snrs)
    times = np.asarray(times)

    # ハードフィルタ（生理的・品質基準）
    ok_amp = amps >= params.amp_min
    ok_snr = snrs >= params.min_snr
    # ASAP（正ピーク）→立ち下がりは負のはず（slope_f < 0）を弱い制約に
    ok_fall = np.isfinite(falls) & (falls < 0)

    keep_mask = ok_amp & ok_snr & ok_fall & np.isfinite(rises)
    times_kept = times[keep_mask]
    peaks_idx_kept = peaks_idx[keep_mask]

    spike_count = int(times_kept.size)
    duration = (t[-1] - t[0]) if (t.size > 1) else np.nan
    firing_rate = (spike_count / duration) if (np.isfinite(duration) and duration > 0) else None

    features = {
        "amplitude": amps[keep_mask],
        "rise_slope": rises[keep_mask],
        "fall_slope": falls[keep_mask],
        "snr": snrs[keep_mask]
    }
    quality = {
        "thr_d1": float(thr),
        "sigma_d1": float(sigma),
        "mu_d1": float(mu),
        "refractory_ms": params.refractory_ms,
        "n_candidates": int(cand.size),
        "n_after_refractory": int(len(peaks_idx)),
        "n_after_quality": int(spike_count)
    }

    return {
        "spike_times": times_kept.tolist(),
        "spike_count": spike_count,
        "firing_rate_hz": firing_rate,
        "peaks_idx": peaks_idx_kept.tolist(),
        "features": features,
        "quality": quality
    }