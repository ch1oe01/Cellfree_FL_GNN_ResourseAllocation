import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Patch


def draw_top_bracket(ax, x0, x1, y, text, fontsize=22):
    """畫上方括號。"""
    h = 0.45
    ax.plot([x0, x1], [y, y], color="black", linewidth=1.6)
    ax.plot([x0, x0], [y, y - h], color="black", linewidth=1.6)
    ax.plot([x1, x1], [y, y - h], color="black", linewidth=1.6)

    ax.text(
        (x0 + x1) / 2,
        y + 0.55,
        text,
        ha="center",
        va="bottom",
        fontsize=fontsize,
        fontweight="bold",
        bbox=dict(facecolor="white", edgecolor="none", pad=2.0)
    )


def draw_left_bracket(ax, x, y0, y1, label, fontsize=22):
    """畫左側 RB 括號，與 grid 完全對齊。"""
    tick = 0.55

    ax.plot([x, x], [y0, y1], color="black", linewidth=1.6)
    ax.plot([x, x + tick], [y0, y0], color="black", linewidth=1.6)
    ax.plot([x, x + tick], [y1, y1], color="black", linewidth=1.6)

    ax.text(
        x - 0.55,
        (y0 + y1) / 2,
        label,
        ha="right",
        va="center",
        fontsize=fontsize,
        fontweight="bold",
        bbox=dict(facecolor="white", edgecolor="none", pad=1.5)
    )


def draw_5g_nr_resource_grid(output_file="nr_resource_grid_final_clean.png"):
    # =========================
    # 5G NR 設定
    # =========================
    # Δf = 30 kHz, normal CP
    # 1 slot = 14 OFDM symbols
    # 1 subframe = 1 ms = 2 slots = 28 OFDM symbols
    # 1 RB = 12 subcarriers

    n_cols = 28
    n_rbs = 3
    subcarriers_per_rb = 12
    n_rows = n_rbs * subcarriers_per_rb  # 36

    fig, ax = plt.subplots(figsize=(16, 8), facecolor="white")
    ax.set_facecolor("white")

    # =========================
    # Resource Grid
    # =========================
    for x in range(n_cols):
        for y in range(n_rows):
            ax.add_patch(Rectangle(
                (x, y),
                1,
                1,
                facecolor="#f5f5f5",
                edgecolor="#9e9e9e",
                linewidth=0.42
            ))

    # =========================
    # 標示一個 OFDM Symbol
    # =========================
    symbol_x = 1
    ax.add_patch(Rectangle(
        (symbol_x, 0),
        1,
        n_rows,
        facecolor="#f6d2a7",
        edgecolor="none",
        alpha=0.65
    ))

    # =========================
    # 標示一個 Resource Element
    # =========================
    re_x, re_y = 1, 2
    ax.add_patch(Rectangle(
        (re_x, re_y),
        1,
        1,
        facecolor="#f6d2a7",
        edgecolor="#c47b32",
        linewidth=1.5
    ))

    # =========================
    # 標示一個 RB：頻率方向 12 個 subcarriers
    # 藍框不要跨整個 slot，避免誤解
    # =========================
    rb_x = 0
    rb_y = 24
    rb_w = 3
    rb_h = 12

    ax.add_patch(Rectangle(
        (rb_x, rb_y),
        rb_w,
        rb_h,
        fill=False,
        edgecolor="#1f77b4",
        linewidth=3.0
    ))

    # =========================
    # Slot 邊界與 RB 邊界輔助線
    # =========================
    ax.plot([14, 14], [0, n_rows], color="#7f7f7f", linewidth=1.1)
    ax.plot([0, n_cols], [12, 12], color="#b0b0b0", linewidth=1.0)
    ax.plot([0, n_cols], [24, 24], color="#b0b0b0", linewidth=1.0)

    # =========================
    # 左側 RB 括號，完全對齊
    # =========================
    bracket_x = -0.75

    draw_left_bracket(ax, bracket_x, 24, 36, "RB 1", fontsize=22)
    draw_left_bracket(ax, bracket_x, 12, 24, "RB 2", fontsize=22)
    draw_left_bracket(ax, bracket_x, 0, 12, "RB 3", fontsize=22)

    # Δf：對齊單一 subcarrier spacing
    draw_left_bracket(ax, bracket_x, 1, 2, r"$\Delta f$", fontsize=23)

    # =========================
    # 上方標註：三層分開
    # =========================
    draw_top_bracket(
        ax,
        0,
        28,
        43.2,
        "1 Subframe = 1 ms",
        fontsize=23
    )

    draw_top_bracket(
        ax,
        0,
        14,
        40.3,
        "1 Slot = 14 OFDM Symbols",
        fontsize=22
    )

    ax.annotate(
        "OFDM Symbol",
        xy=(symbol_x + 0.5, n_rows),
        xytext=(3.9, 37.6),
        fontsize=22,
        fontweight="bold",
        ha="left",
        va="center",
        bbox=dict(facecolor="white", edgecolor="none", pad=2),
        arrowprops=dict(
            arrowstyle="->",
            linewidth=1.5,
            color="black"
        )
    )

    # =========================
    # RB 說明框
    # =========================
    ax.annotate(
        "Resource Block (RB)\n1 RB = 12 Subcarriers",
        xy=(rb_x + rb_w, rb_y + rb_h / 2),
        xytext=(9.4, 18.0),
        fontsize=22,
        fontweight="bold",
        ha="left",
        va="center",
        bbox=dict(
            boxstyle="round,pad=0.35",
            facecolor="white",
            edgecolor="#1f77b4",
            linewidth=1.3
        ),
        arrowprops=dict(
            arrowstyle="->",
            linewidth=1.6,
            color="#1f77b4"
        )
    )

    # =========================
    # RE 說明
    # =========================
    ax.annotate(
        "Resource Element (RE)",
        xy=(re_x + 0.5, re_y + 0.5),
        xytext=(2.0, -2.1),
        fontsize=22,
        fontweight="bold",
        ha="left",
        va="center",
        bbox=dict(facecolor="white", edgecolor="none", pad=2),
        arrowprops=dict(
            arrowstyle="->",
            linewidth=1.6,
            color="#c47b32"
        )
    )

    # =========================
    # 圖例：放右下，不擋主要文字
    # =========================
    legend_items = [
        Patch(
            facecolor="#f6d2a7",
            edgecolor="#c47b32",
            label="Resource Element (RE)"
        ),
        Patch(
            facecolor="none",
            edgecolor="#1f77b4",
            linewidth=3.0,
            label="Resource Block (RB)"
        )
    ]

    legend = ax.legend(
        handles=legend_items,
        loc="lower right",
        bbox_to_anchor=(0.98, 0.23),
        fontsize=19,
        frameon=True,
        fancybox=False
    )

    legend.get_frame().set_facecolor("white")
    legend.get_frame().set_edgecolor("black")
    legend.get_frame().set_alpha(1.0)

    # =========================
    # 版面設定
    # =========================
    ax.set_xlim(-4.1, n_cols + 1.1)
    ax.set_ylim(-3.6, 45.2)

    ax.set_xticks([])
    ax.set_yticks([])

    for spine in ax.spines.values():
        spine.set_visible(False)

    ax.axis("off")

    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches="tight", facecolor="white")
    plt.show()

    print(f"已輸出圖片：{output_file}")


if __name__ == "__main__":
    draw_5g_nr_resource_grid()