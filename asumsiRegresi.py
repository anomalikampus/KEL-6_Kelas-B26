import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.anova import anova_lm
from statsmodels.stats.diagnostic import linear_reset, het_breuschpagan, acorr_breusch_godfrey
from statsmodels.stats.stattools import durbin_watson, jarque_bera
from statsmodels.stats.outliers_influence import variance_inflation_factor as vif
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

def judul(teks): print("\n" + "=" * 70 + "\n" + teks + "\n" + "=" * 70)

df = pd.read_csv("data_bersih.csv")
cols = ["X1", "X2", "X3"]

# --- Eksplorasi & Regresi Sederhana vs Berganda ---
judul("Statistik Deskriptif & Korelasi")
print(df[["Y", "X1", "X2", "X3"]].describe().round(2))
print("\nKorelasi:\n", df[["Y", "X1", "X2", "X3"]].corr().round(2))

judul("Slope Regresi Sederhana (bandingkan dengan koefisien berganda)")
for v in cols:
    s = sm.OLS(df["Y"], sm.add_constant(df[[v]])).fit()
    print(f"{v}: slope = {s.params[v]:.2f}, p = {s.pvalues[v]:.4f}")

# --- Model Regresi Berganda & ANOVA ---
judul("Model Regresi Berganda (OLS) & Selang Kepercayaan 95%")
X = sm.add_constant(df[cols])
m1 = sm.OLS(df["Y"], X).fit()
print(m1.summary())
print("Selang kepercayaan 95%:\n", m1.conf_int().round(2))

judul("ANOVA Regresi (SST, SSR, SSE)")
m0 = smf.ols("Y ~ 1", df).fit()
m1_f = smf.ols("Y ~ X1 + X2 + X3", df).fit()
print(anova_lm(m0, m1_f))

y = df["Y"]
sst = ((y - y.mean()) ** 2).sum(); sse = (m1.resid ** 2).sum(); ssr = sst - sse
k, n = 3, len(df)
msr, mse, mst = ssr / k, sse / (n - k - 1), sst / (n - 1)
print(f"SST = {sst:.2f} | SSR = {ssr:.2f} | SSE = {sse:.2f}")
print(f"KT regresi = {msr:.3f} | KT galat = {mse:.3f} | akar KT galat = {mse**0.5:.3f}")
print(f"R2 = {m1.rsquared:.3f} | Adjusted R2 = {m1.rsquared_adj:.3f}")

# --- Lima Uji Asumsi Klasik ---
judul("Asumsi 1 - Linearitas (Ramsey RESET)")
print(linear_reset(m1, power=3, test_type="fitted", use_f=True))

judul("Asumsi 2 - Normalitas Residual (Shapiro-Wilk & Jarque-Bera)")
print("Shapiro-Wilk:", stats.shapiro(m1.resid))
print("Jarque-Bera (JB, p, skew, kurtosis):", [round(float(v), 4) for v in jarque_bera(m1.resid)])

judul("Asumsi 3 - Homoskedastisitas (Breusch-Pagan)")
lm_bp, p_bp, f_bp, p_fbp = het_breuschpagan(m1.resid, X)
print(f"LM = {lm_bp:.3f}, p = {p_bp:.3f} (F = {f_bp:.3f}, p = {p_fbp:.3f})")

judul("Asumsi 4 - Independensi Galat (Durbin-Watson & Breusch-Godfrey)")
print("Durbin-Watson d =", round(durbin_watson(m1.resid), 3))
bg = acorr_breusch_godfrey(m1, nlags=1, store=False)
print(f"Breusch-Godfrey: LM = {bg[0]:.3f}, p = {bg[1]:.3f}")

judul("Asumsi 5 - Multikolinearitas (VIF)")
print(dict(zip(cols, [round(vif(X.values, i), 2) for i in range(1, X.shape[1])])))

# --- Evaluasi Data Uji (Slide 6-8) ---
judul("Evaluasi Prediksi Data Uji (Split 70:30)")
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.30, random_state=42)
pred = sm.OLS(y_tr, X_tr).fit().predict(X_te)
print(f"Data uji n = {len(y_te)} | RMSE = {np.sqrt(mean_squared_error(y_te, pred)):.3f}")