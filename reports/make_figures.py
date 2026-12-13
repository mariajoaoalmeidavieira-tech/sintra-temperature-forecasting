# Generates the report figures in reports/figures. Run from the reports folder: python make_figures.py
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import TimeSeriesSplit, cross_validate
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 300})
C1, C2, C3, GREY = "#1f5f9e", "#d1772e", "#3a8f5c", "#888888"

df = pd.read_csv("../sintra_daily_raw.csv", index_col=0, parse_dates=True).asfreq("D").interpolate(limit=3)
X = pd.DataFrame(index=df.index)
for c in ["tmax","tmin","tmean","rh","pres","wind","prec"]: X[f"{c}_lag0"] = df[c]
for k in range(1,7): X[f"tmax_lag{k}"] = df["tmax"].shift(k)
for c in ["rh","pres","wind"]:
    for k in (1,2): X[f"{c}_lag{k}"] = df[c].shift(k)
X["tmax_roll7"] = df["tmax"].rolling(7).mean(); X["pres_diff1"] = df["pres"].diff()
X["wdir_sin"] = np.sin(np.deg2rad(df["wdir"])); X["wdir_cos"] = np.cos(np.deg2rad(df["wdir"]))
doy = df.index.day_of_year
X["doy_sin"] = np.sin(2*np.pi*doy/365.25); X["doy_cos"] = np.cos(2*np.pi*doy/365.25)
y = df["tmax"].shift(-1)
d = pd.concat([X, y.rename("y")], axis=1).dropna(); X, y = d.drop(columns="y"), d["y"]
Xtr, Xte, ytr, yte = X.iloc[:-365], X.iloc[-365:], y.iloc[:-365], y.iloc[-365:]
tscv = TimeSeriesSplit(5)
def cvmae(m, Xd): return -cross_validate(m, Xd, ytr, cv=tscv, scoring="neg_mean_absolute_error")["test_score"].mean()
lr = make_pipeline(StandardScaler(), LinearRegression())

# Fig 1: series with train/test split
fig, ax = plt.subplots(figsize=(6.3, 2.0))
ax.plot(df.index, df["tmax"], lw=0.4, c=C1)
ax.axvspan(Xte.index.min(), Xte.index.max(), color=C2, alpha=0.15, lw=0)
ax.text(Xte.index.min(), 41, " test year", color=C2, va="top", fontsize=8)
ax.set_ylabel("Max. temperature (°C)"); ax.set_xlim(df.index.min(), df.index.max())
fig.tight_layout(); fig.savefig("figures/fig_series.png"); plt.close()

# Fig 2: forward selection + PCR side by side
rem, sel, path = list(Xtr.columns), [], []
while rem:
    s = {f: cvmae(lr, Xtr[sel+[f]]) for f in rem}; b = min(s, key=s.get)
    sel.append(b); rem.remove(b); path.append(s[b])
best_n = int(np.argmin(path))+1
pcr = [cvmae(make_pipeline(StandardScaler(), PCA(k), LinearRegression()), Xtr) for k in range(1, 26)]
best_k = int(np.argmin(pcr))+1
cum = np.cumsum(make_pipeline(StandardScaler(), PCA()).fit(Xtr)[-1].explained_variance_ratio_)
fig, axs = plt.subplots(1, 2, figsize=(6.3, 2.3))
axs[0].plot(range(1,26), path, marker="o", ms=2.5, c=C1); axs[0].axvline(best_n, ls="--", c=GREY, lw=0.8)
axs[0].set_xlabel("Number of features"); axs[0].set_ylabel("CV MAE (°C)"); axs[0].set_title("(a) Forward stepwise selection", fontsize=9)
axs[1].plot(range(1,26), pcr, marker="o", ms=2.5, c=C1, label="CV MAE")
axs[1].axvline(best_k, ls="--", c=GREY, lw=0.8)
axs[1].set_xlabel("Number of principal components"); axs[1].set_ylabel("CV MAE (°C)"); axs[1].set_title("(b) PCA + linear regression", fontsize=9)
ax2 = axs[1].twinx(); ax2.plot(range(1,26), cum, c=C2, lw=1, ls=":", label="cum. variance")
ax2.set_ylabel("Cumulative explained variance", color=C2); ax2.tick_params(axis="y", colors=C2); ax2.spines["right"].set_visible(True)
fig.tight_layout(); fig.savefig("figures/fig_selection_pca.png"); plt.close()
print("best_n", best_n, round(path[best_n-1],3), "best_k", best_k, round(pcr[best_k-1],3), "95%:", int(np.argmax(cum>=0.95))+1, "first:", round(path[0],3), sel[:best_n])

# final models on test
best = sel[:best_n]
rf = RandomForestRegressor(n_estimators=200, max_features=1.0, min_samples_leaf=5, random_state=0, n_jobs=-1)
preds = {"Persistence": Xte["tmax_lag0"]}
lrf = make_pipeline(StandardScaler(), LinearRegression()).fit(Xtr[best], ytr); preds["LR (forward)"] = pd.Series(lrf.predict(Xte[best]), index=Xte.index)
rf.fit(Xtr, ytr); preds["Random forest"] = pd.Series(rf.predict(Xte), index=Xte.index)
imp = pd.Series(rf.feature_importances_, index=Xtr.columns).sort_values(ascending=False)
print("RF importance top:", imp.head(4).round(3).to_dict())

# Fig 3: test year obs vs pred (RF) + season MAE
fig, axs = plt.subplots(1, 2, figsize=(6.3, 2.4), gridspec_kw={"width_ratios": [2.2, 1]})
axs[0].plot(yte.index, yte, c="black", lw=0.7, label="Observed")
axs[0].plot(yte.index, preds["Random forest"], c=C2, lw=0.7, label="Random forest")
axs[0].set_ylabel("Max. temperature (°C)"); axs[0].legend(frameon=False, fontsize=7, loc="upper left")
axs[0].set_title("(a) Test year 2025", fontsize=9); axs[0].tick_params(axis="x", labelsize=7)
import matplotlib.dates as mdates; axs[0].xaxis.set_major_formatter(mdates.DateFormatter("%b"))
season = yte.index.month.map({12:"DJF",1:"DJF",2:"DJF",3:"MAM",4:"MAM",5:"MAM",6:"JJA",7:"JJA",8:"JJA",9:"SON",10:"SON",11:"SON"})
order = ["DJF","MAM","JJA","SON"]; w = 0.27
for i,(n,c) in enumerate([("Persistence",GREY),("LR (forward)",C1),("Random forest",C2)]):
    m = (yte-preds[n]).abs().groupby(season).mean().loc[order]
    axs[1].bar(np.arange(4)+(i-1)*w, m.values, w, color=c, label=n)
axs[1].set_xticks(range(4)); axs[1].set_xticklabels(order); axs[1].set_ylabel("MAE (°C)")
axs[1].set_title("(b) Test MAE by season", fontsize=9); axs[1].set_ylim(0, 3.9); axs[1].legend(frameon=False, fontsize=6.5, loc="upper left", ncol=1)
fig.tight_layout(); fig.savefig("figures/fig_test.png"); plt.close()
print("done")
