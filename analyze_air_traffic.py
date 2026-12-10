"""Reproduce all tables, metrics and charts in the European air passenger report."""
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
from matplotlib.colors import ListedColormap
import seaborn as sns

filename = Path("European_Airport_Traffic.csv")
if not filename.exists():
    filename = Path("European_Airport_Traffic.csv")
raw = pd.read_csv(filename)
image_output = Path("output/images")
image_output.mkdir(parents=True, exist_ok=True)
data_output = Path("figures")
data_output.mkdir(exist_ok=True)
sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({"figure.dpi": 120, "savefig.dpi": 300, "font.size": 11,
                     "axes.spines.top": False, "axes.spines.right": False})
blue, orange = "#2364AA", "#C76C25"
def save(fig, name):
    fig.tight_layout()
    fig.savefig(image_output / name, dpi=300, bbox_inches="tight")
    plt.close(fig)

# Audit the original data before selecting non-overlapping categories.
key = ["geo", "TIME_PERIOD", "tra_meas", "tra_cov", "schedule", "unit", "freq"]
print("Shape:", raw.shape, "\nEmpty columns:", raw.columns[raw.isna().all()].tolist())
print("Duplicate rows/keys:", raw.duplicated().sum(), raw.duplicated(key).sum())
print("Missing values, negative counts, zeros:", raw.OBS_VALUE.isna().sum(),
      (raw.OBS_VALUE < 0).sum(), (raw.OBS_VALUE == 0).sum())
assert not raw.duplicated(key).any()
assert raw.OBS_VALUE.notna().all() and (raw.OBS_VALUE >= 0).all()
# Select passengers carried and countries, not overlapping EU aggregates.
d = raw.loc[raw.tra_meas.eq("PAS_CRD") & ~raw.geo.str.startswith("EU"),
            ["geo", "TIME_PERIOD", "tra_cov", "OBS_VALUE"]].copy()
d["date"] = pd.to_datetime(d.TIME_PERIOD, format="%Y-%m", errors="raise")
p = d.pivot(index=["geo","date"], columns="tra_cov", values="OBS_VALUE").sort_index()
assert p.notna().all().all()
assert (p.TOTAL == p.INTL + p.NAT).all()
dates = pd.date_range("2020-01-01", "2025-07-01", freq="MS")
coverage = p.TOTAL.unstack().reindex(columns=dates)
print("Country-months observed/missing:", p.shape[0], coverage.isna().sum().sum())
fig, ax = plt.subplots(figsize=(10, 6.6))
sns.heatmap(coverage.notna(), cmap=ListedColormap(["#E1E5EB",blue]), cbar=False, ax=ax,
            xticklabels=False, yticklabels=True)
ax.set_xticks(np.arange(0,67,6)+0.5, [v.strftime("%b %y") for v in dates[::6]], rotation=45)
ax.set(xlabel="Reporting month (blue = available; grey = absent)",ylabel="Country code")
save(fig,"01_coverage.png")
period = pd.date_range("2020-01-01","2024-12-01",freq="MS")
countries = coverage.index[coverage[period].notna().all(axis=1)]
panel = p.loc[(countries, period), :].reset_index()
panel["year"] = panel.date.dt.year
panel["month"] = panel.date.dt.month
print("Cohort:", len(countries), "country-months:",len(panel), "excluded:", sorted(set(coverage.index)-set(countries)))
v = panel.TOTAL
q1,q3 = v.quantile([.25,.75]); fence = q3+1.5*(q3-q1)
print("Summary:",v.describe(), "skew",v.skew(),"IQR fence",fence,"high", (v>fence).sum(),"zeros",(v==0).sum())
print("Max row:",panel.loc[v.idxmax()].to_dict())
fig, axes = plt.subplots(1,2,figsize=(10,4))
axes[0].hist(v/1e6,bins=35,color=blue,edgecolor="white")
axes[0].set(xlabel="Passengers carried (millions)",ylabel="Country-months",title="Original scale")
axes[1].hist(np.log10(v+1),bins=35,color=blue,edgecolor="white")
axes[1].set(xlabel="log₁₀(passengers + 1)",ylabel="Country-months",title="Log-transformed scale")
save(fig,"02_distribution.png")
fig,ax=plt.subplots(figsize=(9,4))
sns.boxplot(data=panel,x="year",y="TOTAL",color="#9FC5E5",showfliers=True,ax=ax)
ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: f"{x/1e6:g}"))
ax.set(xlabel="Year",ylabel="Passengers carried (millions)")
save(fig,"03_year_box.png")
print("Annual medians", panel.groupby("year").TOTAL.median())
# RQ1. Fixed cohort: country-reported totals (not unique European passengers).
monthly = panel.groupby("date").TOTAL.sum()
annual = monthly.groupby(monthly.index.year).sum()
print("annual",annual,"growth",annual.pct_change()*100)
print("monthly trough and peak",monthly.idxmin(),monthly.min(),monthly.idxmax(),monthly.max())
latest = p.loc[(countries,slice(pd.Timestamp("2025-01-01"),pd.Timestamp("2025-02-01"))),:].reset_index()
early = panel[(panel.year==2024)&(panel.month<=2)]
assert len(latest)==len(early)==62
print("Jan-Feb comparison", early.TOTAL.sum(),latest.TOTAL.sum(),(latest.TOTAL.sum()/early.TOTAL.sum()-1)*100)
fig,ax=plt.subplots(figsize=(10,4.3))
ax.plot(monthly.index,monthly/1e6,color=blue,lw=2,label="Monthly")
ax.plot(monthly.rolling(12,min_periods=12).mean().index,monthly.rolling(12,min_periods=12).mean()/1e6,color=orange,lw=2,label="Trailing 12-month mean")
ax.set(ylabel="Country-reported passengers (millions)",xlabel="Month");ax.legend(frameon=False)
ax.annotate("April 2020", (monthly.idxmin(),monthly.min()/1e6),xytext=(30,30),textcoords="offset points",arrowprops={"arrowstyle":"->"})
save(fig,"04_recovery.png")
a=panel.groupby(["geo","year"]).TOTAL.sum().unstack()
growth=(a[2024]/a[2020]-1)*100
year24=(a[2024]/a[2023]-1)*100
print("growth 20-24",growth.sort_values().to_string())
print("growth23-24",year24.sort_values().to_string())
print("growth median",growth.median(),"2023-24 median",year24.median())
fig,ax=plt.subplots(figsize=(9,6.6))
g=growth.sort_values()
ax.barh(g.index,g,color=blue);ax.set(xlabel="Change in annual passengers, 2020–2024 (%)",ylabel="Country code")
save(fig,"05_recovery_country.png")
# RQ2. Monthly seasonal index normalised to each transport type's annual monthly average.
season = panel[panel.year.between(2022,2024)].groupby(["year","month"])[["INTL","NAT"]].sum()
idx=season.div(season.groupby(level="year").transform("mean"))*100
profile=idx.groupby(level="month").mean()
print("season index",profile.to_string(), "summer shares",season.loc[(slice(None),[6,7,8]),:].sum()/season.sum()*100)
print("season peak trough ratios",profile.max()/profile.min())
fig,ax=plt.subplots(figsize=(9,4.2))
for col,label,color in [("INTL","International",blue),("NAT","National",orange)]:
    ax.plot(profile.index,profile[col],marker="o",label=label,color=color)
ax.axhline(100,color="grey",ls="--",lw=1);ax.set_xticks(range(1,13),["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"])
ax.set(ylabel="Seasonal index (annual monthly mean = 100)",xlabel="Calendar month");ax.legend(frameon=False)
save(fig,"06_season.png")
# Per-country annual mean-normalised monthly total traffic, averaged 2022–24.
s=panel[panel.year.between(2022,2024)].copy()
s["index"]=s.TOTAL/s.groupby(["geo","year"]).TOTAL.transform("mean")*100
heat=s.pivot_table(index="geo",columns="month",values="index",aggfunc="mean")
print("Country season range", (heat.max(axis=1)-heat.min(axis=1)).sort_values().to_string())
fig,ax=plt.subplots(figsize=(9,6.5))
sns.heatmap(heat,cmap="RdBu_r",center=100,ax=ax,cbar_kws={"label":"Index (100 = annual mean)"})
ax.set_xticklabels(["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"],rotation=0)
ax.set(xlabel="Month",ylabel="Country code")
save(fig,"07_country_season.png")
# RQ3. 2024 full-year counts and composition.
c=panel[panel.year.eq(2024)].groupby("geo")[["NAT","INTL","TOTAL"]].sum()
c["national_share"]=100*c.NAT/c.TOTAL
print("2024 composition",c.sort_values("national_share",ascending=False).to_string())
print("weighted domestic share",100*c.NAT.sum()/c.TOTAL.sum(),"country median domestic share",c.national_share.median())
print("top5 volume share",c.TOTAL.nlargest(5).sum()/c.TOTAL.sum()*100)
fig,ax=plt.subplots(figsize=(9,6.5))
z=c.sort_values("national_share")
ax.barh(z.index,z.national_share,color=orange,label="National")
ax.barh(z.index,100-z.national_share,left=z.national_share,color=blue,label="International")
ax.set(xlim=(0,100),xlabel="Share of reported passengers (%)",ylabel="Country code")
ax.legend(loc="lower center",bbox_to_anchor=(.5,1.01),ncol=2,frameon=False)
save(fig,"08_composition.png")
fig,ax=plt.subplots(figsize=(9,4.8))
z=c.nlargest(10,"TOTAL").sort_values("TOTAL")
ax.barh(z.index,z.NAT/1e6,color=orange,label="National")
ax.barh(z.index,z.INTL/1e6,left=z.NAT/1e6,color=blue,label="International")
ax.set(xlabel="2024 country-reported passengers (millions)",ylabel="Country code")
ax.legend(loc="lower center",bbox_to_anchor=(.5,1.01),ncol=2,frameon=False)
save(fig,"09_volume.png")
# Independent check: official EU aggregate, not added to country rows.
eu=raw[(raw.geo=="EU27_2020")&(raw.tra_meas=="PAS_CRD")&(raw.tra_cov=="TOTAL")].copy()
eu["year"]=eu.TIME_PERIOD.str[:4]
e=eu.groupby("year").OBS_VALUE.sum()
print("EU 2024 vs 2023:",(e["2024"]/e["2023"]-1)*100)
panel.to_csv(data_output/"balanced_panel.csv",index=False)
c.to_csv(data_output/"composition_2024.csv")
print("IQR flagged share of volume:",100*v[v>fence].sum()/v.sum())
print("Mean after hypothetical IQR deletion:",v[v<=fence].mean())
print("National zero observations in cohort:",(panel.NAT==0).sum())
print("Total growth 2020–2024:",100*(annual.iloc[-1]/annual.iloc[0]-1))
