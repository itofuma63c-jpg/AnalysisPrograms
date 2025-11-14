#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Sep 20 19:07:09 2025

@author: macuser
"""

import matplotlib.pyplot as plt
from pathlib import Path
import tkinter as tk
from tkinter import filedialog
import pandas as pd
import re
import numpy as np 
from icecream import ic
from ASAP_AP_detection import detect_ap, APDetectParams, plot_trace_with_ap


# ==== 実験フォルダを選ぶ ====
def pick_experiment_dir(title="実験フォルダを選択"):
    root = tk.Tk(); root.withdraw()
    initial_path = '/Volumes/My Passport/FS_ASAP'
    path = filedialog.askdirectory(title=title, initialdir=initial_path)
    return Path(path) if path else None


def parse_session_minutes(name: str) -> int | None:
    """
    session名 → 経過分を整数で返す。
    before_4min -> -4, conditioning -> 0, after_2min -> 2
    想定外は None
    """
    if name.startswith("before_"):
        m = re.findall(r"\d+", name)
        return -int(m[0]) if m else None
    if name == "conditioning":
        return 0
    if name.startswith("after_"):
        m = re.findall(r"\d+", name)
        return int(m[0]) if m else None
    return None


# ==== サブフォルダ並び替え（時系列順: before → conditioning → after） ====
def sort_key_by_name(p: Path):
    mins = parse_session_minutes(p.name)
    return (0, mins) if mins is not None else (99, p.name)



def parse_time_label(name: str, conditioning_as=None):
    if name == "conditioning":
        return conditioning_as
    # 柔軟にマッチ（before_4min, before_4min_probe1 など）
    m1 = re.match(r"^before_(\d+)", name, flags=re.IGNORECASE)
    if m1:
        return -int(m1.group(1))
    m2 = re.match(r"^after_(\d+)", name, flags=re.IGNORECASE)
    if m2:
        return int(m2.group(1))
    return None

# =========EPSP処理ブロック=========
def process_epsp_window(x: np.ndarray,
                        y: np.ndarray,
                        window_start: float,
                        window_sec: float = 15.0,
                        subset_sec: float = 3.0,
                        F0_length: int = 10):
    """
    1つの窓 [window_start, window_start+window_sec) を解析。
    返す: {"center", "avg_trace"(pd.Series), "max_dff"(float), "sub_traces"(list[pd.Series])} or None
    """
    s = float(window_start)
    center = s + window_sec / 2.0

    n_sub = int(window_sec // subset_sec)
    sub_starts = [s + k * subset_sec for k in range(n_sub)]

    sub_traces = []
    for sub_s in sub_starts:
        sub_e = sub_s + subset_sec

        i_start = np.searchsorted(x, sub_s, side='left')
        i_end   = np.searchsorted(x, sub_e, side='left')
        if i_start >= len(x) or i_end <= i_start:
            continue

        i_start_extra = max(0, i_start - F0_length)
        if i_start - i_start_extra < 1:
            continue

        F0 = y[i_start_extra:i_start].mean()
        if not np.isfinite(F0) or F0 == 0:
            continue

        y_sub = y[i_start_extra:i_end]
        dff   = -(y_sub - F0) / F0
        t_rel = x[i_start_extra:i_end] - sub_s
        if len(dff) == 0:
            continue

        sub_traces.append(pd.Series(dff, index=t_rel))

    if len(sub_traces) == 0:
        return None

    dts = [np.median(np.diff(st.index)) for st in sub_traces if len(st) > 1]
    dt  = float(np.median(dts)) if len(dts) else 0.005

    if not np.isfinite(dt) or dt <= 0:
        dt = 0.005

    grid = np.arange(0.0, subset_sec + 1e-12, dt)
    interp_list = [np.interp(grid, st.index.to_numpy(), st.to_numpy(),
                             left=np.nan, right=np.nan) for st in sub_traces]
    stack = np.vstack(interp_list)
    avg_vals  = np.nanmean(stack, axis=0)
    avg_trace = pd.Series(avg_vals, index=grid)
    min_dff = float(np.nanmin(avg_vals[:5]))
    max_dff   = float(np.nanmax(avg_vals[:20]))#最初の100frameの最大値をEPSP ampとする
    max_dff -= min_dff

    return {
        "center": center,
        "avg_trace": avg_trace,
        "max_dff": max_dff,
        "sub_traces": sub_traces
    }


def calculate_epsp(df: pd.DataFrame,
                   window_sec: float = 15.0,
                   step_sec: float = 30.0,
                   start_sec: float = 0.0,
                   subset_sec: float = 3.0,
                   F0_length: int = 10,
                   mode: str = "auto"):
    """
    df: index=時間[s](float), 1列=Signal
    mode:
      - "auto": 記録長が window_sec+ε 以下なら単一窓, 超えるなら多窓
      - "single": 0〜window_sec の単一窓のみ
      - "multi": start_sec から step_sec 刻みで多窓
    戻り: list[dict]
    """
    df = df.sort_index().copy()
    df.index = df.index.astype(float)

    x = df.index.to_numpy()
    y = df.iloc[:, 0].to_numpy()

    if len(x) == 0:
        return []

    t_min = 0
    t_max = float(x.max())
    duration = t_max - t_min

    # 0基準に揃える（既に0始まりなら変化なし）
    if t_min != 0.0:
        x = x - t_min

    # モード決定
    if mode == "auto":
        use_multi = (duration > window_sec + 1e-6)
    elif mode == "single":
        use_multi = False
    elif mode == "multi":
        use_multi = True
    else:
        raise ValueError("mode must be 'auto' | 'single' | 'multi'")

    results = []
    if not use_multi:
        # 単一窓（0〜window_sec）
        out = process_epsp_window(
            x=x, y=y,
            window_start=float(start_sec),
            window_sec=window_sec,
            subset_sec=subset_sec,
            F0_length=F0_length
        )
        if out is not None:
            results.append(out)
        return results

    # 多窓（start_sec から step_sec 刻み）
    starts = np.arange(start_sec, duration - window_sec + 1e-9, step_sec)
    for s in starts:
        out = process_epsp_window(
            x=x, y=y,
            window_start=float(s),
            window_sec=window_sec,
            subset_sec=subset_sec,
            F0_length=F0_length
        )
        if out is not None:
            results.append(out)

    return results



# --- ヘルパ：epsp辞書から最初のwindowを安全に取り出す ---
def first_window(epsp_dict: dict):
    ws = (epsp_dict or {}).get("windows", [])
    return ws[0] if ws else None

# ===== 1) %EPSP（before平均=100%）を計算 =====
def build_percent_epsp(results_list):
    """
    results_list（mainが返すリスト）から
    - conditioning を除外
    - 各セッションの w0['max_dff'] を取り出し
    - before_* の平均を 100% として %EPSP を計算
    戻り: DataFrame(columns=['session','time_min','max_dff','percent'])
    """
    rows = []
    for entry in results_list:
        session = entry.get("session", "")
        if session == "conditioning":
            continue
        tmin = parse_time_label(session)
        if tmin is None:
            continue
        w0 = first_window(entry.get("epsp"))
        if not w0:
            continue
        max_dff = w0.get("max_dff", np.nan)
        rows.append({"session": session, "time_min": tmin, "max_dff": max_dff})

    df = pd.DataFrame(rows).dropna(subset=["max_dff"])
    if df.empty:
        raise ValueError("max_dff が見つかりませんでした。")

    # before_* だけ抽出して平均（基準）
    base = df[df["time_min"] < 0]["max_dff"].mean()
    if not np.isfinite(base) or base == 0:
        raise ValueError("before_* セッションの平均が計算できません（不足 or 0）。")

    df["percent"] = (df["max_dff"] / base) * 100.0
    # 時間順に整列
    df = df.sort_values("time_min").reset_index(drop=True)
    return df

# ===== 2) %EPSP の時系列を描画 =====
def plot_percent_epsp(df_percent, title="%EPSP (before mean = 100%) vs time"):
    """
    df_percent: build_percent_epsp の戻り値
    """
    x = df_percent["time_min"].to_numpy()
    y = df_percent["percent"].to_numpy()
    
    plt.figure()
    plt.plot(x, y, marker="o")
    
    plt.axhline(100.0, linestyle="--")  # 基準ライン
    plt.xlabel("Session time (min)  [before < 0, after > 0]")
    plt.ylabel("%EPSP (max ΔF/F0 normalized to before mean)")
    plt.ylim(bottom=0)
    plt.title(title)
    plt.tight_layout()
    plt.axvline(x=0, color="red", linestyle="--")
    plt.show()

# ===== 3) avg_trace を Excel に書き出す（conditioning 除外、各セッションを列に） =====
def build_avg_trace_table(results_list):
    """
    conditioning を除く各セッションの avg_trace（w0）を
    相対時間（0–15s）で横に結合した DataFrame を返す。
    index: 相対時間[s], columns: セッション名
    """
    # まず全セッションの最初のwindowの grid を収集して共通化
    series_list = []
    for entry in results_list:
        session = entry.get("session", "")
        if session == "conditioning":
            continue
        w0 = first_window(entry.get("epsp"))
        if not w0:
            continue
        avg_trace = w0.get("avg_trace", None)  # pd.Series (index=time, values=ΔF/F0)
        if avg_trace is None or len(avg_trace) == 0:
            continue
        s = pd.Series(np.asarray(avg_trace.values, float),
                      index=np.asarray(avg_trace.index, float),
                      name=session)
        series_list.append(s)

    if not series_list:
        raise ValueError("avg_trace が見つかりませんでした。")

    # 共通グリッドに内挿して横結合
    # 代表dtは最初のSeriesの刻みから推定（安全策として最小刻みを採用）
    dts = []
    for s in series_list:
        if len(s.index) > 1:
            dts.append(np.median(np.diff(s.index)))
    dt = float(np.nanmin(dts)) if dts else 0.005
    if not np.isfinite(dt) or dt <= 0:
        dt = 0.005

    # grid の上限は全Seriesの最大時間の最小値（共通部分）に合わせるのが安全
    tmax_common = min([float(s.index.max()) for s in series_list])
    grid = np.arange(0.0, tmax_common + 1e-12, dt)

    cols = {}
    for s in series_list:
        vals = np.interp(grid, s.index.to_numpy(), s.to_numpy(), left=np.nan, right=np.nan)
        cols[s.name] = vals

    df_traces = pd.DataFrame(cols, index=grid)
    df_traces.index.name = "rel_time_sec"
    return df_traces


# --- 図1：conditioningを除く全セッションの avg_trace を重ね描き ---
from matplotlib.cm import get_cmap

def plot_avg_trace_overlays(results_list, title="EPSP avg_trace overlays (exclude conditioning)"):
    plt.figure(figsize=(6, 4))

    # before と after セッションを分類
    before_entries = [e for e in results_list if "before" in e.get("session", "").lower()]
    after_entries = [e for e in results_list if "after" in e.get("session", "").lower()]

    # カラーマップ（寒色: Blues, 暖色: OrRd）
    cmap_before = get_cmap("Blues")
    cmap_after = get_cmap("OrRd")
    plt.xlim(0, 0.5)
    plotted = 0

    def plot_group(entries, cmap):
        nonlocal plotted
        n = len(entries)
        for i, entry in enumerate(entries):
            session = entry.get("session", "")
            if session == "conditioning":
                continue
            w0 = first_window(entry.get("epsp"))
            if not w0:
                continue
            avg_trace = w0.get("avg_trace", None)
            if avg_trace is None or len(avg_trace) == 0:
                continue

            x = np.asarray(avg_trace.index, dtype=float)
            y = np.asarray(avg_trace.values, dtype=float)
            ok = np.isfinite(x) & np.isfinite(y)
            if not np.any(ok):
                continue

            # 0.3〜1.0 の範囲でグラデーション
            color = cmap(0.3 + 0.7 * i / max(n - 1, 1))
            plt.plot(x[ok], y[ok], color=color, linewidth=2, label=session)
            plotted += 1

    # before → after の順でプロット
    plot_group(before_entries, cmap_before)
    plot_group(after_entries, cmap_after)

    if plotted == 0:
        print("[WARN] overlay対象の avg_trace が見つかりませんでした。")
        return

    plt.xlabel("Time within window (s)")
    plt.ylabel("ΔF/F0 (avg)")
    plt.title(title)
    plt.legend(loc="upper right", fontsize=8)
    plt.tight_layout()
    plt.show()




def plot_avg_and_sub_traces(results_list, title="avg_trace and sub_traces per session"):
    """
    各セッションごとに avg_trace と sub_traces を同じプロットに重ね書きして表示する。
    before系は寒色、after系は暖色でグラデーション表示。
    """
    print('hey')
    for entry in results_list:
        session = entry.get("session", "")
        if session == "conditioning":
            continue  # 除外

        w0 = first_window(entry.get("epsp"))
        if not w0:
            continue

        avg_trace = w0.get("avg_trace", None)   # pd.Series
        sub_traces = w0.get("sub_traces", None) # list of pd.Series
        if avg_trace is None or len(avg_trace) == 0:
            continue

        # カラーマップを選択（before→青系, after→赤系）
        if "before" in session.lower():
            cmap = get_cmap("Blues")
        elif "after" in session.lower():
            cmap = get_cmap("OrRd")
        else:
            cmap = get_cmap("gray")

        plt.figure(figsize=(6, 4))

        # sub_tracesをグラデーションで描画
        if sub_traces:
            n = len(sub_traces)
            for i, st in enumerate(sub_traces):
                x = np.asarray(st.index, dtype=float)
                y = np.asarray(st.values, dtype=float)
                ok = np.isfinite(x) & np.isfinite(y)
                if np.any(ok):
                    color = cmap(0.3 + 0.7 * i / max(n - 1, 1))  # 0.3〜1.0の範囲でグラデーション
                    plt.plot(x[ok], y[ok], color=color, alpha=0.4, linewidth=0.8)

        # avg_traceを強調（中間色）
        x = np.asarray(avg_trace.index, dtype=float)
        y = np.asarray(avg_trace.values, dtype=float)
        ok = np.isfinite(x) & np.isfinite(y)
        if np.any(ok):
            plt.plot(x[ok], y[ok], color=cmap(0.9), linewidth=2.2, label="avg_trace")

        plt.xlabel("Time within window (s)")
        plt.ylabel("ΔF/F0")
        plt.title(f"Session: {session}")
        plt.legend(loc="upper right", fontsize=8)
        plt.tight_layout()
        plt.xlim(left=0, right=3.0)
        plt.show()



        
# =========活動電位処理ブロック=========

def detect_spikes(series: pd.Series, params: APDetectParams):
    """
    detect_ap の薄いラッパー:
    - 入力: series（index=Time[sec], values=Signal）
    - 出力: detect_ap の DataFrame と AP 時刻のリスト
    """
    res_df = detect_ap(series, params)
    spike_mask = res_df["is_ap"].to_numpy(dtype=bool)
    spike_times = res_df.loc[spike_mask, "peak_time"].tolist()
    spike_idx   = res_df.loc[spike_mask, "peak_index"].astype(int).tolist()
    return {
        "results_df": res_df,
        "spike_times": spike_times,
        "spike_index": spike_idx,
    }

def count_evoked_sponta(ap_result: dict, t_evoked=(0.0, 15.0), t_sponta=(15.0, 30.0)) -> tuple[int, int]:
    """
    ap_result: detect_spikes()の戻り（'spike_times' が True判定APのみの時刻リスト）
    指定ウィンドウでAP数をカウントして返す
    """
    ts = np.asarray(ap_result.get("spike_times", []), dtype=float)

    evoked = int(np.sum((t_evoked[0] <= ts) & (ts < t_evoked[1])))
    sponta = int(np.sum((t_sponta[0] <= ts) & (ts < t_sponta[1])))
    ic(evoked, sponta)
    return evoked, sponta


def build_ap_times_table(results_list: list[dict]) -> pd.DataFrame:
    """
    シート 'AP_times' 用:
    列 = フォルダ名（conditioning含む）
    値 = 各セッションの AP 時刻（長さを NaN で合わせる）
    """
    cols = {}
    maxlen = 0
    for entry in results_list:
        sess = entry.get("session", "")
        ap = entry.get("ap", {})
        ts = list(map(float, ap.get("spike_times", [])))
        cols[sess] = ts
        maxlen = max(maxlen, len(ts))
    # 長さ揃え
    for k, v in cols.items():
        if len(v) < maxlen:
            v = v + [np.nan] * (maxlen - len(v))
            cols[k] = v
    df = pd.DataFrame(cols)
    df.index.name = "index"
    return df


def build_percent_firing(results_list: list[dict], which: str) -> pd.DataFrame:
    """
    which: 'evoked' | 'sponta'
    conditioning を除外し、before群平均を100%として % of baseline を算出
    返り: DataFrame(columns=['session','time_min','count','percent'])
    """
    rows = []
    for entry in results_list:
        sess = entry.get("session", "")
        if sess == "conditioning":
            continue
        tmin = parse_time_label(sess)
        if tmin is None:
            continue
        ev = entry.get("evoked_firing")
        sp = entry.get("sponta_firing")
        cnt = ev if which == "evoked" else sp
        if cnt is None:
            continue
        rows.append({"session": sess, "time_min": tmin, "count": int(cnt)})

    # ★ ここで空判定→空でも列を持つDFを返す（以降の処理を安定化）
    if not rows:
        return pd.DataFrame(columns=["session", "time_min", "count", "percent"])

    df = pd.DataFrame(rows).sort_values("time_min").reset_index(drop=True)

    base = df.loc[df["time_min"] < 0, "count"].mean()
    if not np.isfinite(base) or base == 0:
        df["percent"] = np.nan
    else:
        df["percent"] = (df["count"] / base) * 100.0
    return df

# ========= 既存の export_epsp_excel を拡張してAP情報を書き出し =========
def export_to_excel(results_list, exp_root: Path, cell_num, filename: str | None = None):
    """
    追記: 
      - シート 'AP_times' に AP 時刻表
      - シート 'evoked' / 'sponta' に % of baseline（index=Time(min), value=%）
    既存:
      - シート 'percent'（%EPSP）
      - シート 'avg_trace'
    """
    df_percent = build_percent_epsp(results_list)          # 既存（EPSP）
    df_traces  = build_avg_trace_table(results_list)       # 既存（EPSP）
    df_ap_times = build_ap_times_table(results_list)       # 新規
    df_evoked = build_percent_firing(results_list, "evoked")
    df_sponta = build_percent_firing(results_list, "sponta")

    if filename is None:
        filename = f"{exp_root.name}_Cell{cell_num}_EPSP_AP_summary.xlsx"
    out_path = Path(exp_root) / filename

    with pd.ExcelWriter(out_path, engine="xlsxwriter") as xw:
        # 既存
        df_percent.to_excel(xw, sheet_name="percent", index=False)
        df_traces.to_excel(xw, sheet_name="avg_trace")
        # 新規
        df_ap_times.to_excel(xw, sheet_name="AP_times", index=False)

        # index=Time(min), value=% の形式に整形して出力
        if not df_evoked.empty:
            ev = df_evoked.set_index("time_min")[["percent"]].rename(columns={"percent": "% of baseline"})
            ev.index.name = "Time (min)"
            ev.to_excel(xw, sheet_name="evoked")
        else:
            pd.DataFrame(columns=["Time (min)", "% of baseline"]).to_excel(xw, sheet_name="evoked", index=False)

        if not df_sponta.empty:
            sp = df_sponta.set_index("time_min")[["percent"]].rename(columns={"percent": "% of baseline"})
            sp.index.name = "Time (min)"
            sp.to_excel(xw, sheet_name="sponta")
        else:
            pd.DataFrame(columns=["Time (min)", "% of baseline"]).to_excel(xw, sheet_name="sponta", index=False)

    print(f"[OK] Excel に出力しました: {out_path}")
    
# ==== 追加: evoked / sponta の % of baseline を1枚に描画 ====
def plot_firing_percent(results_list: list[dict],
                        title: str | None = "Evoked / Sponta firing (% of baseline)",
                        xlim: tuple[float, float] | None = None,
                        ylim: tuple[float, float] = (0, 200),                     
                        save_path: str | None = None,
                        show: bool = True):
    """
    results_list から evoked / sponta の % of baseline を同一図内に描画
    - x: Time (min)
    - y: % of baseline
    """
    ev_df = build_percent_firing(results_list, "evoked")   # cols: session, time_min, count, percent
    sp_df = build_percent_firing(results_list, "sponta")

    if ev_df.empty and sp_df.empty:
        raise ValueError("evoked / sponta のいずれもデータが空です")

    plt.figure()
    if not ev_df.empty:
        ev_df = ev_df.sort_values("time_min")
        plt.plot(ev_df["time_min"], ev_df["percent"], marker="o", linestyle="-", label="Evoked", color="orange")
    if not sp_df.empty:
        sp_df = sp_df.sort_values("time_min")
        plt.plot(sp_df["time_min"], sp_df["percent"], marker="s", linestyle="-", label="Sponta", color="blue")

    # ベースライン(100%)の補助線
    plt.axhline(100.0, linestyle="--", linewidth=1, label="Baseline = 100%")

    plt.xlabel("Time (min)")
    plt.ylabel("% of baseline")
    plt.axvline(x=0, color="red", linestyle="--")
    if title:
        plt.title(title)
    plt.legend()

    if xlim is not None:
        plt.xlim(*xlim)
    if ylim is not None:
        plt.ylim(*ylim)

    plt.grid(True, alpha=0.3)

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    if show:
        plt.show()
        
def plot_raster(results_list, tmin=0.0, tmax=30.0, title="Raster plot of APs"):
    sess_spikes = []
    for entry in results_list:
        sess = entry.get("session", "")
        ts = np.asarray(entry.get("ap", {}).get("spike_times", []), dtype=float)
        ts = ts[(ts >= tmin) & (ts <= tmax)]
        ts.sort()
        sess_spikes.append((sess, ts.tolist()))

    if not sess_spikes:
        print("[WARN] ラスタープロット用のAPが見つかりません")
        return

    # 並び替え（共通キー）
    sess_spikes.sort(key=lambda x: sort_key_by_name(Path(x[0])))

    # ラベルは parse_session_minutes を使って "-4", "0", "2" 形式に
    def _label(name: str) -> str:
        m = parse_session_minutes(name)
        return str(m) if m is not None else name

    sessions = [s for s, _ in sess_spikes]
    spikes   = [sp for _, sp in sess_spikes]
    ylabels  = [_label(s) for s in sessions]

    fig_h = max(3, 0.4 * len(spikes))
    fig, ax = plt.subplots(figsize=(10, fig_h))
    ax.eventplot(spikes, orientation="horizontal",
                 lineoffsets=np.arange(len(spikes)),
                 linelengths=0.8, linewidths=0.8)
    ax.set_xlim(tmin, tmax)
    ax.set_ylim(-1, len(spikes))
    ax.set_yticks(np.arange(len(spikes)))
    ax.set_yticklabels(ylabels)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("min")
    ax.set_title(title)
    ax.grid(True, axis="x", alpha=0.3)
    plt.tight_layout()
    plt.show()
      
def main():
    params = APDetectParams(
        f0_window_sec=1,
        f0_quantile=0.05,
        refractory_sec=0.005,
        dff_thr=0.03
        ,
        radius=5
    )

    exp_root = pick_experiment_dir()
    if not exp_root:
        print("キャンセルされました")
        return None, [], None   # ★ 戻り値3つに

    cell_num = int(input("解析する Cell番号を入力してください (例: 1) >>> "))
    cell_dirname = f"cell{cell_num:02d}"

    results_list = []

    subdirs = [p for p in exp_root.iterdir() if p.is_dir()]
    subdirs = sorted(subdirs, key=sort_key_by_name)

    for sdir in subdirs:
        signal_path = sdir / cell_dirname / "signal.csv"
        if not signal_path.exists():
            print(f"[SKIP] {signal_path} が見つかりません"); continue

        df = pd.read_csv(signal_path)
        df = df[500:]
        if not {"Time", "Signal"} <= set(df.columns):
            print(f"[WARN] {signal_path} の列名が不正（Time, Signal 必須）"); continue

        # Series
        series = pd.Series(df["Signal"].to_numpy(), index=df["Time"].to_numpy())

        # EPSP: 0–15s の最初の窓だけ
        wins_all = calculate_epsp(
            df.set_index("Time")[["Signal"]],
            window_sec=15.0,
            step_sec=30.0,
            start_sec=0.0,
            mode="multi"
        )
        epsp = {"windows": wins_all[:1]}

        # AP 検知
        ap = detect_spikes(series, params)

        # 可視化（任意）
        plot_trace_with_ap(series, ap["results_df"], dff_thr=params.dff_thr, show=False)
        plt.xlim(0, 5)
        plt.title(f"Trace with AP detections: {sdir.name}")
        plt.show()

        # ★ ここで発火数カウント（conditioning は除外）
        if sdir.name != "conditioning":
            evoked_cnt, sponta_cnt = count_evoked_sponta(
                ap, t_evoked=(0.0, 15.0), t_sponta=(15.0, 30.0)
            )
        else:
            evoked_cnt, sponta_cnt = None, None

        # ★ ここで results_list に格納（ループ内）
        results_list.append({
            "session": sdir.name,
            "series": series,
            "epsp": epsp,
            "ap": ap,
            "evoked_firing": evoked_cnt,
            "sponta_firing": sponta_cnt,
        })

    print(f"Cell{cell_num:02d}: {len(results_list)} 条件を処理しました")

    # %firing の図をここで描画してOK（到達不能でない位置）
    plot_firing_percent(
        results_list,
        title=f"{exp_root.name} : Firing (% baseline) : T={params.dff_thr}",
        xlim=None, ylim=(0, 200),
        save_path=None, show=True
    )

    return exp_root, results_list, cell_num


    

if __name__ == "__main__":
    
    exp_root, results_list, cell_num = main()
    if exp_root is not None and results_list:
        # 図の描画
        plot_avg_trace_overlays(results_list)
        df_percent = build_percent_epsp(results_list)
        #plot_avg_and_sub_traces(results_list)
        plot_percent_epsp(df_percent)
        export_to_excel(results_list, exp_root, cell_num)
        plot_raster(
            results_list,
            tmin=0.0,
            tmax=30.0,
            title=f"Raster plot of APs : {exp_root.name}"
        )
