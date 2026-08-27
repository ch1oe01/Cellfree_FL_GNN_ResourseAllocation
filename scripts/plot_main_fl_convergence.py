import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


OUT_DIR = "./results/figures"
os.makedirs(OUT_DIR, exist_ok=True)


FILES = [
    {
        "path": "./results/static_fl_priority_power_history.csv",
        "label": "Static FL-GNN",
    },
    {
        "path": "./results/traj_fl_priority_power_parts_history.csv",
        "label": "Trajectory FL-GNN",
    },
]


def choose_y_col(df):
    for c in ["val_loss", "global_loss", "train_loss", "avg_local_loss", "loss"]:
        if c in df.columns:
            return c
    raise KeyError(f"No usable loss column found. Columns = {list(df.columns)}")


def choose_x_col(df):
    for c in ["round", "epoch", "global_round"]:
        if c in df.columns:
            return c
    return None


plt.figure(figsize=(10, 6))

plotted = 0

for item in FILES:
    path = item["path"]
    label = item["label"]

    if not os.path.exists(path):
        print(f"[SKIP] File not found: {path}")
        continue

    df = pd.read_csv(path)

    x_col = choose_x_col(df)
    y_col = choose_y_col(df)

    if x_col is None:
        x = range(1, len(df) + 1)
    else:
        x = df[x_col]

    plt.plot(
        x,
        df[y_col],
        marker="o",
        linewidth=2.2,
        markersize=4.5,
        label=label
    )
    plotted += 1

if plotted == 0:
    raise RuntimeError("No FL history files were plotted. Please check CSV paths.")

plt.xlabel("FL Round", fontsize=17)
plt.ylabel("Loss", fontsize=17)
plt.title("Main FL Training Convergence", fontsize=20)
plt.xticks(fontsize=14)
plt.yticks(fontsize=14)
plt.grid(True)
plt.legend(fontsize=15)
plt.tight_layout()

out = os.path.join(OUT_DIR, "main_fl_loss_convergence.png")
plt.savefig(out, dpi=300)
print(f"Saved: {out}")
