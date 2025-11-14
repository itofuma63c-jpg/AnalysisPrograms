# asap_ap_detect.py
# ------------------------------------------------------------
# ASAPの平均輝度(pd.Series, index=秒)から活動電位(AP)候補を検知し、
# 各ピークのΔF/F0を推定してヒストグラムを描画する最小モジュール
# ------------------------------------------------------------

from dataclasses import dataclass
from typing import Tuple
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


@dataclass
class APDetectParams:
    # F0推定に使う過去窓の長さ[秒]
    f0_window_sec: float = 1
    # F0を近似する分位点 q (例: 0.1 = 10%分位)
    f0_quantile: float = 0.95
    # 微分の符号反転(+ → -)でピーク判定する際の最小間隔[秒]
    refractory_sec: float = 0.005
    # 数値安定化用の極小値
    eps: float = 1e-12
    #検知用閾値
    dff_thr: float = 0.09 
    #
    radius: int = 4
    


def _estimate_quantile_by_mad(x: np.ndarray, q: float) -> float:
    """
    ローリング厳密分位は高コストなので、区間xのq分位を
    median - alpha * 1.4826 * MAD で近似（q<0.5想定）
    """
    if x.size == 0 or np.all(np.isnan(x)):
        return np.nan
    med = np.nanmedian(x)
    mad = np.nanmedian(np.abs(x - med))
    alpha = (0.5 - q) / 0.5  # q=0.1 -> 0.8
    return med - alpha * 1.4826 * mad


def _series_to_numpy(data: pd.Series) -> Tuple[np.ndarray, np.ndarray, float]:
    """pd.Series(index=秒) → (t, v, dt)"""
    if not isinstance(data, pd.Series):
        raise TypeError("data は pd.Series を想定しています")
    t = data.index.to_numpy()
    v = data.to_numpy()
    if t.ndim != 1 or v.ndim != 1:
        raise ValueError("data は1次元の Series を想定しています")
    if len(t) < 3:
        raise ValueError("データ点が少なすぎます")
    dt = np.nanmedian(np.diff(t))
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("index(秒)が単調増加の等間隔に近い必要があります")
    return t, v, float(dt)

# 追加関数：候補インデックスを±radiusフレームで局所最小に微修正
def _refine_min_iterative(raw: np.ndarray, idxs: np.ndarray, radius: int = 3, max_iter: int = 20) -> np.ndarray:
    """
    各候補インデックスを、±radiusフレームの局所最小に繰り返し移動。
    値が変わらなくなるか max_iter に達するまで while ループで更新。
    """
    if len(idxs) == 0:
        return idxs

    n = raw.size
    refined = []

    for i in idxs:
        current = i
        for _ in range(max_iter):
            a = max(0, current - radius)
            b = min(n - 1, current + radius)
            local = raw[a:b+1]
            j = a + int(np.nanargmin(local))
            if j == current:
                break
            current = j
        refined.append(current)

    return np.unique(np.array(refined, dtype=int))


# detect_ap 内の候補決定～間引きの部分を以下に差し替え
def detect_ap(data: pd.Series, params: APDetectParams) -> pd.DataFrame:
    """
    （前略）…
    - 候補点は差分符号列から抽出し、その後 ±3frame の局所最小に更新してから F0・ΔF/F0 を計算
    """
    t, raw, dt = _series_to_numpy(data)

    # 差分の符号列
    d = np.diff(raw)
    sign = np.sign(d)

    # 例：(-,-,+) または (-,+,+) を候補にする（必要に応じて既存のロジックを使ってください）
    candidates = []
    for i in range(1, len(sign) - 1):
        s0, s1, s2 = sign[i - 1], sign[i], sign[i + 1]
        if (s0 < 0 and s1 < 0 and s2 > 0) or (s0 < 0 and s1 > 0 and s2 > 0):
            candidates.append(i + 1)
    cross = np.array(candidates, dtype=int)

    # ★ 追加：±3frame で局所最小へ微修正（候補更新）
    refined = _refine_min_iterative(raw, cross, radius=params.radius, max_iter=20)

    # 近接ピークの間引き（refractory を「微修正後」に適用）
    min_gap = max(1, int(round(params.refractory_sec / dt)))
    if refined.size > 1 and min_gap > 1:
        kept = [refined[0]]
        for idx in refined[1:]:
            if idx - kept[-1] >= min_gap:
                kept.append(idx)
        peak_idx = np.array(kept, dtype=int)
    else:
        peak_idx = refined.astype(int)

    # --- 以降はそのまま（F0 推定と -ΔF/F0 計算、判定など） ---
    win = max(1, int(round(params.f0_window_sec / dt)))
    records = []
    for i in peak_idx:
        start = max(0, i - win)
        seg = raw[start:i]
        F0 = _estimate_quantile_by_mad(seg, params.f0_quantile)
        peak_val = raw[i]

        if np.isnan(F0) or not np.isfinite(F0):
            amp_signed = np.nan
        else:
            denom = F0 if abs(F0) > params.eps else (np.sign(F0) or 1.0) * params.eps
            dff = (peak_val - F0) / denom
            amp_signed = -dff  # 計算後に負号付与

        is_ap = bool(np.isfinite(amp_signed) and (amp_signed >= params.dff_thr))

        records.append(
            dict(
                peak_time=t[i],
                peak_index=int(i),
                peak_value=float(peak_val),
                F0=float(F0) if np.isfinite(F0) else np.nan,
                amplitude_dff0=float(amp_signed) if np.isfinite(amp_signed) else np.nan,
                is_ap=is_ap,
            )
        )

    return pd.DataFrame.from_records(records)


def plot_amplitude_hist(results: pd.DataFrame, bins: int | str = "auto", show: bool = True):
    """
    ΔF/F0振幅のヒストグラムを描画
    """
    if results.empty:
        raise ValueError("結果が空です。先に detect_ap を実行してください。")
    amps = results["amplitude_dff0"].to_numpy()
    amps = amps[np.isfinite(amps)]

    plt.figure()
    plt.hist(amps, bins=bins)
    plt.xlabel("ΔF/F0 (amplitude)")
    plt.ylabel("Count")
    plt.title("AP candidate amplitudes (ΔF/F0)")
    if show:
        plt.show()

def plot_trace_with_ap(data: pd.Series, results: pd.DataFrame, dff_thr: float, show: bool = True):
    if results.empty:
        raise ValueError("results が空です")

    t = data.index.to_numpy()
    v = data.to_numpy()

    ap_mask = results["is_ap"].to_numpy(dtype=bool)
    ap_times = results.loc[ap_mask, "peak_time"].to_numpy()
    ap_idx   = results.loc[ap_mask, "peak_index"].to_numpy(dtype=int)

    # ★ ここを reindex ではなく index で直接参照
    ap_vals = v[ap_idx] if len(ap_idx) else np.array([])

    plt.figure()
    plt.plot(t, v, label="Fluorescence (ASAP)")
    if len(ap_idx):
        plt.scatter(ap_times, ap_vals, marker="x", color='red',  s=60, label=f"AP ( -ΔF/F0 ≥ {dff_thr:.2f} )")
    plt.xlabel("Time (s)")
    plt.xlim(15, 20)
    plt.ylabel("Intensity (a.u.)")
    plt.title("Trace with AP detections")
    plt.legend()
    if show:
        plt.show()

        
if __name__ == "__main__":
    # ==== 入力 ====
    data_path = r"G:\FS_ASAP\20250914\20250914_ASAP_A_ctrl\before_2min\cell01\signal.csv"
    default_fs = 200.0  # Time列が無い場合のデフォルト(200 Hz)

    # ==== CSV読込 ====
    df = pd.read_csv(data_path)

    # 列名の標準化（大小区別ゆるく判定）
    cols_lower = {c.lower(): c for c in df.columns}

    # 候補: 'time', 't', 'sec', 'seconds'
    time_col = None
    for cand in ("time", "t", "sec", "seconds"):
        if cand in cols_lower:
            time_col = cols_lower[cand]
            break

    # 輝度列の推定（Time 列以外で最初の数値列）
    value_col = None
    for c in df.columns:
        if c != time_col and pd.api.types.is_numeric_dtype(df[c]):
            value_col = c
            break

    # 1列CSVの場合: その単一列を値とみなす
    if value_col is None and df.shape[1] == 1 and pd.api.types.is_numeric_dtype(df.iloc[:, 0]):
        value_col = df.columns[0]

    if value_col is None:
        raise ValueError("輝度データの列が見つかりませんでした。数値列を含むCSVにしてください。")

    # ==== Series(index=秒)化 ====
    if time_col is not None and pd.api.types.is_numeric_dtype(df[time_col]):
        t = df[time_col].to_numpy(dtype=float)
        v = df[value_col].to_numpy(dtype=float)
        # 時刻が単調増加でない場合はソート
        order = np.argsort(t)
        t = t[order]
        v = v[order]
        series = pd.Series(v, index=t)
    else:
        # Time列がない → デフォルトサンプリングで等間隔時間を生成
        n = len(df[value_col])
        dt = 1.0 / float(default_fs)
        t = np.arange(0, n * dt, dt)[:n]
        v = df[value_col].to_numpy(dtype=float)
        series = pd.Series(v, index=t)

    # ==== 検知実行 ====
    params = APDetectParams()
    results = detect_ap(series, params)

    # ==== 出力（表示・ヒストグラム） ====
    print(f"# of AP candidates: {len(results)}")
    if not results.empty:
        print(results.head())

    plot_amplitude_hist(results, bins="auto", show=True)
    plot_trace_with_ap(series, results, dff_thr=params.dff_thr, show=True)




