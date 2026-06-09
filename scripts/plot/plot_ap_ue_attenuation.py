# scripts/plot/plot_ap_ue_attenuation.py
import argparse
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize


# ============================================================
# 論文圖用字體大小設定
# ============================================================
plt.rcParams.update({
    "font.size": 14,
    "axes.titlesize": 18,
    "axes.labelsize": 16,
    "xtick.labelsize": 13,
    "ytick.labelsize": 13,
    "legend.fontsize": 13,
    "figure.titlesize": 18,
})


# ============================================================
# 論文圖用 colormap
# 使用 viridis 的截斷版本，保留原本黃綠色系，
# 但避開最亮黃色，讓線條在白底上更清楚。
# ============================================================
ATTENUATION_CMAP = LinearSegmentedColormap.from_list(
    "muted_viridis",
    plt.cm.viridis(np.linspace(0.05, 0.82, 256)),
)


def get_ap_pos(ap_pos, sample_idx=0, time_idx=None):
    """
    取得 AP 位置。

    支援格式：
      ap_pos [A,3]
      ap_pos [N,A,3]
      ap_pos [N,T,A,3]
    """
    if ap_pos.ndim == 2:
        return ap_pos

    if ap_pos.ndim == 3:
        return ap_pos[sample_idx]

    if ap_pos.ndim == 4:
        if time_idx is None:
            time_idx = 0
        return ap_pos[sample_idx, time_idx]

    raise ValueError(f"Unsupported ap_pos shape: {ap_pos.shape}")


def get_ue_pos(ue_pos, sample_idx=0, time_idx=None):
    """
    取得 UE 位置。

    支援格式：
      ue_pos [U,3]
      ue_pos [N,U,3]
      ue_pos [N,T,U,3]
    """
    if ue_pos.ndim == 2:
        return ue_pos

    if ue_pos.ndim == 3:
        return ue_pos[sample_idx]

    if ue_pos.ndim == 4:
        if time_idx is None:
            time_idx = 0
        return ue_pos[sample_idx, time_idx]

    raise ValueError(f"Unsupported ue_pos shape: {ue_pos.shape}")


def get_beta(beta, sample_idx=0, time_idx=None):
    """
    取得單一 snapshot 的 beta。

    支援格式：
      beta [A,U]
      beta [N,A,U]
      beta [N,T,A,U]
    """
    if beta.ndim == 2:
        return beta

    if beta.ndim == 3:
        return beta[sample_idx]

    if beta.ndim == 4:
        if time_idx is None:
            time_idx = 0
        return beta[sample_idx, time_idx]

    raise ValueError(f"Unsupported beta shape: {beta.shape}")


def make_norm(vmin=None, vmax=None):
    """
    建立 color normalization。

    預設：
      vmin = 70 dB
      vmax = 125 dB

    這個範圍比 60~120 更不容易讓顏色集中在亮黃端。
    """
    if vmin is None:
        vmin = 70.0

    if vmax is None:
        vmax = 125.0

    if vmax <= vmin:
        raise ValueError(f"vmax must be larger than vmin. Got vmin={vmin}, vmax={vmax}")

    return Normalize(vmin=float(vmin), vmax=float(vmax), clip=True)


def plot_ap_ue_attenuation(
    npz_path,
    sample_idx,
    time_idx,
    out_path,
    max_links=None,
    top_l=None,
    title=None,
    vmin=70.0,
    vmax=125.0,
):
    """
    繪製 AP–UE 訊號衰減空間圖。

    線段顏色代表 AP–UE 間的訊號衰減：

        attenuation_db = -10 log10(beta)

    數值越大代表衰減越嚴重。
    """

    d = np.load(npz_path)

    required = ["beta", "ap_pos", "ue_pos"]
    for k in required:
        if k not in d.files:
            raise KeyError(f"{npz_path} missing required key: {k}")

    beta = get_beta(d["beta"], sample_idx=sample_idx, time_idx=time_idx)
    ap_pos = get_ap_pos(d["ap_pos"], sample_idx=sample_idx, time_idx=time_idx)
    ue_pos = get_ue_pos(d["ue_pos"], sample_idx=sample_idx, time_idx=time_idx)

    # beta: [A,U]
    A, U = beta.shape

    # 只取 x, y 平面座標
    ap_xy = ap_pos[:, :2]
    ue_xy = ue_pos[:, :2]

    # 訊號衰減，數值越大代表衰減越嚴重
    attenuation_db = -10.0 * np.log10(beta + 1e-30)

    segments = []
    values = []

    if top_l is not None:
        # 每個 UE 只畫最強 Top-L 個 AP，圖會比較清楚
        top_l = max(1, min(int(top_l), A))

        for u in range(U):
            strongest_aps = np.argsort(-beta[:, u])[:top_l]

            for a in strongest_aps:
                segments.append([ap_xy[a], ue_xy[u]])
                values.append(attenuation_db[a, u])

    else:
        # 畫所有 AP-UE links
        for a in range(A):
            for u in range(U):
                segments.append([ap_xy[a], ue_xy[u]])
                values.append(attenuation_db[a, u])

    segments = np.asarray(segments, dtype=np.float32)
    values = np.asarray(values, dtype=np.float32)

    # 若線太多，可隨機抽樣避免圖太亂
    if max_links is not None and len(values) > int(max_links):
        rng = np.random.default_rng(1234)
        idx = rng.choice(len(values), size=int(max_links), replace=False)
        segments = segments[idx]
        values = values[idx]

    norm = make_norm(vmin=vmin, vmax=vmax)

    fig, ax = plt.subplots(figsize=(8.5, 8.5))

    # 使用截斷版 viridis，保留黃綠感，但避開過亮黃色
    lc = LineCollection(
        segments,
        array=values,
        cmap=ATTENUATION_CMAP,
        norm=norm,
        linewidths=0.70,
        alpha=0.78,
    )
    ax.add_collection(lc)

    cbar = fig.colorbar(lc, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("AP-UE attenuation (dB)", fontsize=16)
    cbar.ax.tick_params(labelsize=13)

    # AP 位置
    ax.scatter(
        ap_xy[:, 0],
        ap_xy[:, 1],
        marker="^",
        s=95,
        edgecolors="black",
        linewidths=0.8,
        label="AP",
        zorder=3,
    )

    # UE 位置
    ax.scatter(
        ue_xy[:, 0],
        ue_xy[:, 1],
        marker="o",
        s=65,
        edgecolors="black",
        linewidths=0.7,
        label="UE",
        zorder=4,
    )

    ax.set_xlabel("x position (m)", fontsize=16)
    ax.set_ylabel("y position (m)", fontsize=16)

    if title is None:
        if time_idx is None:
            title = f"AP-UE attenuation map, sample={sample_idx}"
        else:
            title = f"AP-UE attenuation map, sample={sample_idx}, time={time_idx}"

    ax.set_title(title, fontsize=18, pad=12)
    ax.legend(loc="upper right", fontsize=13, frameon=True)
    ax.tick_params(axis="both", labelsize=13)
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.set_aspect("equal", adjustable="box")

    # 自動設定邊界
    all_xy = np.vstack([ap_xy, ue_xy])
    margin = 10.0
    ax.set_xlim(all_xy[:, 0].min() - margin, all_xy[:, 0].max() + margin)
    ax.set_ylim(all_xy[:, 1].min() - margin, all_xy[:, 1].max() + margin)

    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close(fig)

    print(f"Saved attenuation map to: {out_path}")

    # 輸出簡單統計
    print("========== Attenuation statistics ==========")
    print(f"AP count: {A}")
    print(f"UE count: {U}")
    print(f"Links plotted: {len(values)}")
    print(f"Colorbar vmin : {float(vmin):.3f} dB")
    print(f"Colorbar vmax : {float(vmax):.3f} dB")
    print(f"Attenuation min : {values.min():.3f} dB")
    print(f"Attenuation mean: {values.mean():.3f} dB")
    print(f"Attenuation max : {values.max():.3f} dB")


def plot_beta_heatmap(
    npz_path,
    sample_idx,
    time_idx,
    out_path,
    title=None,
    vmin=70.0,
    vmax=125.0,
):
    """
    繪製 AP–UE 訊號衰減矩陣 heatmap。

    x 軸：UE index
    y 軸：AP index
    顏色：attenuation_db = -10 log10(beta)
    """

    d = np.load(npz_path)

    if "beta" not in d.files:
        raise KeyError(f"{npz_path} missing required key: beta")

    beta = get_beta(d["beta"], sample_idx=sample_idx, time_idx=time_idx)

    attenuation_db = -10.0 * np.log10(beta + 1e-30)

    norm = make_norm(vmin=vmin, vmax=vmax)

    fig, ax = plt.subplots(figsize=(10.5, 6.5))

    im = ax.imshow(
        attenuation_db,
        aspect="auto",
        origin="lower",
        cmap=ATTENUATION_CMAP,
        norm=norm,
    )

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("AP-UE attenuation (dB)", fontsize=16)
    cbar.ax.tick_params(labelsize=13)

    ax.set_xlabel("UE index", fontsize=16)
    ax.set_ylabel("AP index", fontsize=16)

    if title is None:
        if time_idx is None:
            title = f"AP-UE attenuation matrix, sample={sample_idx}"
        else:
            title = f"AP-UE attenuation matrix, sample={sample_idx}, time={time_idx}"

    ax.set_title(title, fontsize=18, pad=12)
    ax.tick_params(axis="both", labelsize=13)

    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close(fig)

    print(f"Saved attenuation heatmap to: {out_path}")


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--npz", type=str, required=True)
    ap.add_argument("--sample", type=int, default=0)
    ap.add_argument("--time", type=int, default=None)

    ap.add_argument("--out_map", type=str, required=True)
    ap.add_argument("--out_heatmap", type=str, default=None)

    ap.add_argument("--top_l", type=int, default=None)
    ap.add_argument("--max_links", type=int, default=None)

    # Colorbar 範圍，預設 70~125 dB。
    # 如果你的圖太亮，可以把 vmax 加大，例如 --vmax 130。
    # 如果你的圖太暗，可以把 vmax 降低，例如 --vmax 120。
    ap.add_argument("--vmin", type=float, default=70.0)
    ap.add_argument("--vmax", type=float, default=125.0)

    args = ap.parse_args()

    plot_ap_ue_attenuation(
        npz_path=args.npz,
        sample_idx=int(args.sample),
        time_idx=args.time,
        out_path=args.out_map,
        max_links=args.max_links,
        top_l=args.top_l,
        vmin=float(args.vmin),
        vmax=float(args.vmax),
    )

    if args.out_heatmap is not None:
        plot_beta_heatmap(
            npz_path=args.npz,
            sample_idx=int(args.sample),
            time_idx=args.time,
            out_path=args.out_heatmap,
            vmin=float(args.vmin),
            vmax=float(args.vmax),
        )


if __name__ == "__main__":
    main()