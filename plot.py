import numpy as np
import matplotlib.pyplot as plt


def generate_ap_positions(area_size=300, num_ap_per_side=8, jitter_std=10, seed=7):
    rng = np.random.default_rng(seed)

    grid = np.linspace(20, area_size - 20, num_ap_per_side)
    xx, yy = np.meshgrid(grid, grid)
    ap_positions = np.column_stack([xx.ravel(), yy.ravel()])

    jitter = rng.normal(loc=0.0, scale=jitter_std, size=ap_positions.shape)
    ap_positions = ap_positions + jitter
    ap_positions = np.clip(ap_positions, 0, area_size)

    return ap_positions


def generate_hotspot_ue_positions(
    area_size=300,
    num_ues=40,
    num_hotspots_range=(2, 4),
    hotspot_std=25,
    seed=42
):
    rng = np.random.default_rng(seed)

    num_hotspots = rng.integers(num_hotspots_range[0], num_hotspots_range[1] + 1)

    # 熱點中心，避免太靠邊界
    hotspot_centers = rng.uniform(low=50, high=area_size - 50, size=(num_hotspots, 2))

    ue_positions = []
    ue_hotspot_ids = []

    for _ in range(num_ues):
        hid = rng.integers(0, num_hotspots)
        center = hotspot_centers[hid]
        ue = center + rng.normal(loc=0.0, scale=hotspot_std, size=2)
        ue = np.clip(ue, 0, area_size)

        ue_positions.append(ue)
        ue_hotspot_ids.append(hid)

    return np.array(ue_positions), hotspot_centers, np.array(ue_hotspot_ids)


def apply_original_style(ax, area_size=300):
    ax.set_xlim(0, area_size)
    ax.set_ylim(0, area_size)
    ax.set_aspect("equal", adjustable="box")

    # 白底
    ax.set_facecolor("white")
    ax.figure.set_facecolor("white")

    # 黑框
    for spine in ax.spines.values():
        spine.set_color("black")
        spine.set_linewidth(1.2)

    # 淡灰格線
    ax.grid(True, linestyle="--", linewidth=0.7, alpha=0.35, color="gray")

    # 放大字體
    ax.set_xlabel("X-coordinates (meters)", fontsize=16, fontweight="bold")
    ax.set_ylabel("Y-coordinates (meters)", fontsize=16, fontweight="bold")
    ax.tick_params(axis="both", labelsize=13)


def plot_hotspot_field(
    ap_positions,
    ue_positions,
    area_size=300,
    output_file="hotspot_field_large_font.png"
):
    fig, ax = plt.subplots(figsize=(7.5, 7.5), facecolor="white")

    # AP
    ax.scatter(
        ap_positions[:, 0],
        ap_positions[:, 1],
        marker="s",
        s=65,
        color="#1f77b4",
        edgecolors="black",
        linewidths=0.5,
        label=f"Access Points (APs, N={len(ap_positions)})"
    )

    # UE
    ax.scatter(
        ue_positions[:, 0],
        ue_positions[:, 1],
        marker="o",
        s=55,
        color="#ff7f0e",
        edgecolors="black",
        linewidths=0.5,
        label=f"User Equipments (UEs, N={len(ue_positions)})"
    )

    apply_original_style(ax, area_size)

    legend = ax.legend(
        loc="upper right",
        fontsize=13,
        frameon=True
    )
    legend.get_frame().set_facecolor("white")
    legend.get_frame().set_edgecolor("black")
    legend.get_frame().set_linewidth(0.9)
    legend.get_frame().set_alpha(1.0)

    plt.tight_layout()
    plt.savefig(output_file, dpi=300, facecolor="white")
    plt.show()

    print(f"已輸出：{output_file}")


if __name__ == "__main__":
    AREA_SIZE = 300
    NUM_UES = 40

    ap_positions = generate_ap_positions(
        area_size=AREA_SIZE,
        num_ap_per_side=8,
        jitter_std=10,
        seed=7
    )

    ue_positions, hotspot_centers, ue_hotspot_ids = generate_hotspot_ue_positions(
        area_size=AREA_SIZE,
        num_ues=NUM_UES,
        num_hotspots_range=(2, 4),
        hotspot_std=25,
        seed=42
    )

    plot_hotspot_field(
        ap_positions=ap_positions,
        ue_positions=ue_positions,
        area_size=AREA_SIZE,
        output_file="hotspot_field_large_font.png"
    )