import io
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

BASE_DIR = Path("figures")
BASE_DIR.mkdir(parents=True, exist_ok=True)
csv_path = Path("data/processed/train_clean.csv") if Path("data/processed/train_clean.csv").exists() else Path("cleaned_data.csv")

if not csv_path.exists():
    raise FileNotFoundError(f"الملف غير موجود في المسار: {csv_path}")

df = pd.read_csv(csv_path)

# دالة مساعدة لحفظ الصور بأمان داخل مجلدات OneDrive دون خطأ Errno 22
def save_fig_safe(fig, filename):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=300, bbox_inches="tight")
    out_path = BASE_DIR / filename
    with open(out_path, "wb") as f:
        f.write(buf.getvalue())
    plt.close(fig)

# دالة مساعدة لتطبيق الإطار الرباعي الرمادي الفاتح المطابق لصور الـ IEEE
def style_ieee_axes(ax, grid_axis="both"):
    for spine in ["top", "right", "left", "bottom"]:
        ax.spines[spine].set_visible(True)
        ax.spines[spine].set_color("#CCCCCC")
        ax.spines[spine].set_linewidth(0.9)
    ax.grid(True, axis=grid_axis, linestyle="-", color="#E0E0E0", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", length=0)

# 2. إعدادات التنسيق العامة
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 10.5,
    "axes.titleweight": "normal",
    "axes.labelsize": 10,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9.5,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

NORMAL_COLOR = "#2B7A9B"
FAILURE_COLOR = "#CC4452"
CONDITION_LABELS = {0: "Normal", 1: "Failure"}

quality_order = ["L", "M", "H"]
sensor_cols = [
    ("air_temperature_k", "Air temperature (K)"),
    ("process_temperature_k", "Process temperature (K)"),
    ("rotational_speed_rpm", "Rotational speed (rpm)"),
    ("torque_nm", "Torque (Nm)"),
    ("tool_wear_min", "Tool wear (min)"),
]

df_plot = df.copy()
df_plot["Condition"] = df_plot["machine_failure"].map(CONDITION_LABELS)

# ==============================================================================
# Fig. 1: توزيع الأعطال حسب جودة المنتج (مطابق تماماً لـ Fig. 1)
# ==============================================================================
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.1))

ct = pd.crosstab(df["product_quality"], df["machine_failure"]).reindex(quality_order)
ct.rename(columns=CONDITION_LABELS).plot(
    kind="bar",
    ax=axes[0],
    color=[NORMAL_COLOR, FAILURE_COLOR],
    width=0.72,
    edgecolor="none",
)
axes[0].set_title("Operating condition by product quality", pad=16)
axes[0].set_xlabel("Product quality", labelpad=8)
axes[0].set_ylabel("Number of observations", labelpad=8)
axes[0].set_xticklabels(quality_order, rotation=0)
axes[0].set_ylim(0, 6080)
axes[0].legend(title=None, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 0.96))
style_ieee_axes(axes[0], grid_axis="both")

fail_rate = (
    df.groupby("product_quality")["machine_failure"]
    .mean()
    .reindex(quality_order)
    * 100
)
bars = axes[1].bar(
    quality_order,
    fail_rate.values,
    color=FAILURE_COLOR,
    width=0.62,
)
axes[1].set_title("Failure rate within each quality grade", pad=16)
axes[1].set_xlabel("Product quality", labelpad=8)
axes[1].set_ylabel("Failure rate (%)", labelpad=8)
axes[1].set_ylim(0, 4.15)
style_ieee_axes(axes[1], grid_axis="both")

for bar, rate in zip(bars, fail_rate.values):
    axes[1].text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.06,
        f"{rate:.2f}%",
        ha="center",
        va="bottom",
        fontsize=9.5,
    )

plt.tight_layout()
save_fig_safe(fig, "fig1_failure_by_quality.png")

# ==============================================================================
# Fig. 2: منحنيات التوزيع (KDE) للحساسات (مطابق تماماً لـ Fig. 2)
# ==============================================================================
fig, axes = plt.subplots(3, 2, figsize=(10.5, 11.8))
axes_flat = axes.flatten()

for idx, (col, label) in enumerate(sensor_cols):
    ax = axes_flat[idx]
    for cond, color in [("Normal", NORMAL_COLOR), ("Failure", FAILURE_COLOR)]:
        subset = df_plot[df_plot["Condition"] == cond]
        sns.kdeplot(
            data=subset,
            x=col,
            color=color,
            label=cond,
            fill=False,
            linewidth=1.8,
            ax=ax,
        )
    ax.set_title(label, pad=12)
    ax.set_xlabel(label, labelpad=6)
    ax.set_ylabel("Density", labelpad=6)
    ax.legend(title=None, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 0.96))
    style_ieee_axes(ax, grid_axis="both")

axes_flat[-1].axis("off")
fig.suptitle("Sensor distributions: normal operation versus failure", fontsize=12.5, y=1.01)
plt.tight_layout()
save_fig_safe(fig, "fig2_sensor_kde.png")

# ==============================================================================
# Fig. 3: الصناديق البيانية (Boxplots) للحساسات (مطابق تماماً لـ Fig. 3)
# ==============================================================================
fig, axes = plt.subplots(3, 2, figsize=(10.5, 11.8))
axes_flat = axes.flatten()

for idx, (col, label) in enumerate(sensor_cols):
    ax = axes_flat[idx]
    sns.boxplot(
        data=df_plot,
        x="Condition",
        y=col,
        order=["Normal", "Failure"],
        hue="Condition",
        palette={"Normal": NORMAL_COLOR, "Failure": FAILURE_COLOR},
        legend=False,
        width=0.62,
        flierprops=dict(marker="o", markersize=2.5, markerfacecolor="#444444", markeredgecolor="none"),
        linewidth=1.1,
        ax=ax,
    )
    ax.set_title(label, pad=12)
    ax.set_xlabel("")
    ax.set_ylabel(label, labelpad=6)
    style_ieee_axes(ax, grid_axis="y")

axes_flat[-1].axis("off")
fig.suptitle("Sensor boxplots by operating condition", fontsize=12.5, y=1.01)
plt.tight_layout()
save_fig_safe(fig, "fig3_sensor_boxplots.png")

# ==============================================================================
# Fig. 4: مصفوفة الارتباط (Pearson Correlation Heatmap - مطابق تماماً لـ Fig. 4)
# ==============================================================================
numeric_cols = [
    "air_temperature_k",
    "process_temperature_k",
    "rotational_speed_rpm",
    "torque_nm",
    "tool_wear_min",
    "machine_failure",
    "twf",
    "hdf",
    "pwf",
    "osf",
    "rnf",
]
corr_matrix = df[numeric_cols].corr(method="pearson")

fig, ax = plt.subplots(figsize=(9.0, 7.4))
sns.heatmap(
    corr_matrix,
    annot=True,
    fmt=".2f",
    cmap="RdBu_r",
    center=0,
    vmin=-1,
    vmax=1,
    square=True,
    linewidths=0.6,
    linecolor="white",
    cbar_kws={"label": "Pearson correlation", "shrink": 0.85},
    annot_kws={"size": 8.5},
    ax=ax,
)
ax.set_title("Correlation heatmap of numeric analysis variables", pad=16)
plt.xticks(rotation=90, ha="center")
plt.yticks(rotation=0)
ax.tick_params(axis="both", length=0)
plt.tight_layout()
save_fig_safe(fig, "fig4_correlation_heatmap.png")

# ==============================================================================
# Fig. 5: الفروق المعيارية (Standardized Differences - مطابق تماماً لـ Fig. 5)
# ==============================================================================
normal_df = df[df["machine_failure"] == 0]
failure_df = df[df["machine_failure"] == 1]

smd_records = []
for col, label in sensor_cols:
    mean_diff = failure_df[col].mean() - normal_df[col].mean()
    overall_sd = df[col].std(ddof=1)
    smd = mean_diff / overall_sd if overall_sd > 0 else 0.0
    smd_records.append({"feature": label, "smd": smd})

smd_df = pd.DataFrame(smd_records).sort_values("smd", ascending=True)

fig, ax = plt.subplots(figsize=(8.5, 4.4))

colors = [FAILURE_COLOR if val >= 0 else NORMAL_COLOR for val in smd_df["smd"]]
ax.barh(
    smd_df["feature"],
    smd_df["smd"],
    color=colors,
    height=0.72,
    edgecolor="none",
)

ax.axvline(0, color="black", linewidth=1.1, zorder=3)
style_ieee_axes(ax, grid_axis="both")

ax.set_title("Standardized difference: failure minus normal", pad=14)
ax.set_xlabel("Difference in means / overall standard deviation", labelpad=8)
ax.set_ylabel("")
ax.set_xlim(-0.31, 1.12)
ax.set_xticks([-0.2, 0.0, 0.2, 0.4, 0.6, 0.8, 1.0])

plt.tight_layout()
save_fig_safe(fig, "fig5_standardized_differences.png")

print(f"All 5 images saved successfully to: {BASE_DIR}")