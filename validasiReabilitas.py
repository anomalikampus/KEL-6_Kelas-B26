import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.outliers_influence import OLSInfluence

def judul(t): print("\n" + "=" * 70 + "\n" + t + "\n" + "=" * 70)

df = pd.read_csv("data_bersih.csv")
var_items = {
    "X1 (Kelengkapan Fitur)": ["X1_1", "X1_2", "X1_3"],
    "X2 (Kemudahan Fitur)":   ["X2_1", "X2_2", "X2_3"],
    "X3 (Hambatan Fitur Pro)": ["X3_1", "X3_2", "X3_3"],
    "Y (Manfaat Akademik)":   ["Y_1",  "Y_2"],
}

def cronbach_alpha(d):
    k = d.shape[1]
    return k / (k - 1) * (1 - d.var(ddof=1).sum() / d.sum(axis=1).var(ddof=1))

# --- BAGIAN A: VALIDITAS TERKOREKSI & RELIABILITAS ---
for nama, items in var_items.items():
    Q = df[items]
    judul(f"Validitas & Reliabilitas: {nama}")
    print(Q.agg(["mean", "std"]).round(2).T)

    total = Q.sum(axis=1)
    for b in items:
        r, p = stats.pearsonr(Q[b], total - Q[b])  # korelasi terkoreksi
        print(f"  {b}: r_terkoreksi = {r:.3f}, p = {p:.4f}", "-> valid" if p < 0.05 else "-> TIDAK valid")

    print("  Cronbach's alpha =", round(cronbach_alpha(Q), 3))
    if len(items) > 2:
        print("  Alpha jika butir dihapus:",
              {b: float(round(cronbach_alpha(Q.drop(columns=b)), 3)) for b in items})

# --- BAGIAN B: DIAGNOSTIK OUTLIER (Leverage, Cook's D, IQR) ---
judul("Diagnostik Outlier (Leverage, Cook's D, Studentized Residual & IQR)")
cols = ["X1", "X2", "X3"]
X = sm.add_constant(df[cols])
m = sm.OLS(df["Y"], X).fit()

inf = OLSInfluence(m); N = len(df)
diag = pd.DataFrame({
    "resid_stud": inf.resid_studentized_external,
    "leverage":   inf.hat_matrix_diag,
    "cooks_d":    inf.cooks_distance[0]
})
print(f"Ambang: leverage > {2*4/N:.3f} | Cook's D > {4/N:.4f} | |resid_stud| > 3")
print(diag.sort_values("cooks_d", ascending=False).head(5).round(3))

q1, q3 = df["Y"].quantile([.25, .75]); iqr = q3 - q1
print(f"Pagar IQR Y: {q1 - 1.5*iqr:.2f} sampai {q3 + 1.5*iqr:.2f} | baris di luar:",
      list(df.index[(df["Y"] < q1 - 1.5*iqr) | (df["Y"] > q3 + 1.5*iqr)] + 1))

# --- TROUBLESHOOTING: REGRESI ROBUST (HUBER) & GALAT BAKU HC3 ---
judul("Troubleshooting: Perbandingan OLS vs RLM (Huber) vs HC3")
rob = sm.RLM(df["Y"], X, M=sm.robust.norms.HuberT()).fit()
hc3 = sm.OLS(df["Y"], X).fit(cov_type="HC3")
print(pd.DataFrame({
    "OLS": m.params, "RLM (Huber)": rob.params,
    "SE OLS": m.bse, "SE RLM": rob.bse,
    "SE HC3": hc3.bse, "p HC3": hc3.pvalues
}).round(3))