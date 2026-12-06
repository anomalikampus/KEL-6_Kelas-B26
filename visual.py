import pandas as pd
import statsmodels.api as sm
import matplotlib.pyplot as plt

df = pd.read_csv("data_bersih.csv")
X = sm.add_constant(df[["X1", "X2", "X3"]])
y = df["Y"]
m1 = sm.OLS(y, X).fit()

plt.rcParams["font.size"] = 10

# 1. Gambar 1: Aktual vs Prediksi (sesuai Slide 10)
fig, ax = plt.subplots(figsize=(6, 5), dpi=150)
ax.scatter(m1.predict(X), y, color="#1F3B73", s=38, alpha=0.85)
ax.plot([1, 5], [1, 5], color="#8B2635", linewidth=1.8)
ax.set(
    xlim=(1, 5),
    ylim=(1, 5),
    xlabel="Prediksi model (skor Likert 1-5)",
    ylabel="Aktual (skor Likert 1-5)",
)
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.savefig("gambar1_aktual_vs_prediksi.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# 2. Gambar 2: Q-Q Plot Residual (label bahasa Indonesia, tanpa judul di dalam plot)
fig, ax = plt.subplots(figsize=(6, 5), dpi=150)
sm.qqplot(m1.resid, line="s", ax=ax, markerfacecolor="#1F3B73", markeredgecolor="#1F3B73", alpha=0.85)
ax.get_lines()[1].set_color("#8B2635")
ax.get_lines()[1].set_linewidth(1.8)
ax.set(
    xlabel="Kuantil teoritis",
    ylabel="Kuantil residual",
)
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.savefig("gambar2_qqplot_residual.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# 3. Gambar 3: Grafik Batang Koefisien Regresi (B)
urutan = ["X3", "X2", "X1"]
label_map = {
    "X1": "Kelengkapan Fitur (X1)",
    "X2": "Kemudahan Fitur (X2)",
    "X3": "Hambatan Fitur Pro (X3)",
}
labels = [label_map[k] for k in urutan]
coefs = [m1.params[k] for k in urutan]
pvals = [m1.pvalues[k] for k in urutan]
colors = ["#1F3B73" if p < 0.05 else "#94A3B8" for p in pvals]

fig, ax = plt.subplots(figsize=(6.8, 3.0), dpi=150)
bars = ax.barh(labels, coefs, color=colors, height=0.55)
ax.axvline(0, color="#334155", linewidth=1.0)
ax.set_xlim(0, max(coefs) + 0.18)
ax.set_xlabel("Koefisien regresi B (kenaikan skor Y per +1 poin X)")
ax.spines[["top", "right"]].set_visible(False)

for bar, b, p in zip(bars, coefs, pvals):
    teks = f"+{b:.3f} (p = {p:.3f}*)" if p < 0.05 else f"+{b:.3f} (tidak signifikan)"
    ax.text(
        b + 0.012,
        bar.get_y() + bar.get_height() / 2,
        teks,
        va="center",
        ha="left",
        fontsize=9.5,
        fontweight="bold" if p < 0.05 else "normal",
        color="#1F2937" if p < 0.05 else "#64748B",
    )

plt.tight_layout()
plt.savefig("gambar3_koefisien_regresi.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# 4. Opsional: Donut Chart Proporsi R² (untuk mengganti donut 33,3% bawaan Canva)
r2_pct = m1.rsquared * 100
fig, ax = plt.subplots(figsize=(4.5, 4.5), dpi=150)
ax.pie(
    [r2_pct, 100 - r2_pct],
    labels=[f"Dijelaskan model\n({r2_pct:.1f}%)", f"Faktor lain\n({100 - r2_pct:.1f}%)"],
    colors=["#1F3B73", "#CBD5E1"],
    startangle=90,
    counterclock=False,
    wedgeprops={"width": 0.38, "edgecolor": "white"},
)
ax.text(0, 0, f"R²\n{r2_pct:.1f}%", ha="center", va="center", fontsize=14, fontweight="bold", color="#1F3B73")
plt.tight_layout()
plt.savefig("gambar4_proporsi_r2.png", dpi=300, bbox_inches="tight")
plt.close(fig)

print("Selesai! 4 grafik tersimpan (300 DPI).")