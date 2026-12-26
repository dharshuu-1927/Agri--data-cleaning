"""Week 3: clean a HYPOTHETICAL agribusiness price dataset and draw charts.
All numbers are simulated for demonstration; they are not real market data.
Run: python clean_and_visualize.py   (needs pandas, numpy, matplotlib)
"""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(42)
BASE = {"Banana": 2000, "Turmeric": 7500, "Coconut": 3000}
DISTRICTS = ["Erode", "Theni", "Coimbatore", "Thanjavur"]

def make_raw():
    rows = []
    for d in pd.date_range("2021-01-01", "2025-12-01", freq="MS"):
        for district in DISTRICTS:
            for crop, base in BASE.items():
                season = np.sin(2 * np.pi * (d.month - 3) / 12)
                arrivals = max(5, 100 - 30 * season + rng.normal(0, 12))
                price = base * (1 + .15 * season - .002 * (arrivals - 100) + rng.normal(0, .06))
                rows.append([d.strftime("%Y-%m-%d"), district, crop, round(price), round(arrivals, 1)])
    df = pd.DataFrame(rows, columns=["date", "district", "crop", "price", "arrivals"])
    # Inject the problems that raw data commonly has
    pick = lambda n: rng.choice(len(df), n, replace=False)
    for i in pick(60):
        df.loc[i, "district"] = rng.choice([df.district[i].upper(), " " + df.district[i].lower() + " "])
    for i in pick(40):
        df.loc[i, "date"] = pd.to_datetime(df.date[i]).strftime("%d/%m/%Y")
    df.loc[pick(30), "price"] = np.nan
    df.loc[pick(20), "arrivals"] = np.nan
    idx = pick(20)
    df.loc[idx[:10], "price"] = (df.loc[idx[:10], "price"] / 100).round(2)  # per kg
    df.loc[idx[10:], "price"] = df.loc[idx[10:], "price"] * 3             # spikes
    return pd.concat([df, df.iloc[pick(25)]], ignore_index=True)

def clean(raw):
    log = {"raw_rows": len(raw)}
    df = raw.copy()
    fixed = df.district.str.strip().str.title()
    log["names_fixed"] = int((fixed != df.district).sum())
    df["district"] = fixed
    slash = df.date.str.contains("/")
    log["dates_fixed"] = int(slash.sum())
    df.loc[slash, "date"] = pd.to_datetime(df.date[slash], format="%d/%m/%Y").dt.strftime("%Y-%m-%d")
    df["date"] = pd.to_datetime(df.date, format="%Y-%m-%d")
    before = len(df)
    df = df.drop_duplicates(["date", "district", "crop"]).reset_index(drop=True)
    log["duplicates_removed"] = before - len(df)
    median = df.groupby("crop").price.transform("median")
    unit = df.price < median * .05
    log["unit_fixed"] = int(unit.sum())
    df.loc[unit, "price"] *= 100
    for col in ["price", "arrivals"]:
        log[f"missing_{col}"] = int(df[col].isna().sum())
        df[f"{col}_imputed"] = df[col].isna()
        # median of the same crop, year and month in other districts
        df[col] = df[col].fillna(df.groupby(["crop", "date"])[col].transform("median"))
        df[col] = df[col].fillna(df.groupby("crop")[col].transform("median"))
    g = df.groupby(["crop", df.date.dt.year]).price
    q1, q3 = g.transform("quantile", .25), g.transform("quantile", .75)
    df["outlier"] = (df.price < q1 - 1.5 * (q3 - q1)) | (df.price > q3 + 1.5 * (q3 - q1))
    log["outliers_flagged"] = int(df.outlier.sum())
    df["month"] = df.date.dt.month
    df["price_index"] = (df.price / df.groupby("crop").price.transform("median") * 100).round(1)
    log["clean_rows"] = len(df)
    return df, log

def charts(raw, df):
    use = df[~df.outlier]
    def done(name):
        plt.tight_layout(); plt.savefig(name, dpi=200); plt.close()
    plt.figure(figsize=(6.5, 3))
    (use.groupby(["month", "crop"]).price_index.mean().unstack()).plot(ax=plt.gca(), marker="o")
    plt.xticks(range(1, 13)); plt.xlabel("Month"); plt.ylabel("Price index (median = 100)"); done("line.png")
    fig, ax = plt.subplots(1, 2, figsize=(6.5, 2.8))
    t = raw[raw.crop == "Turmeric"].price.dropna()
    ax[0].boxplot(t); ax[0].set_title("Raw", fontsize=9)
    ax[1].boxplot(df[(df.crop == "Turmeric") & ~df.outlier].price); ax[1].set_title("Cleaned", fontsize=9)
    ax[0].set_ylabel("Turmeric price (Rs/quintal)"); done("box.png")
    plt.figure(figsize=(6.5, 3))
    for c, s in use.groupby("crop"):
        plt.scatter(s.arrivals, s.price_index, s=8, label=c, alpha=.6)
    plt.xlabel("Arrivals (tonnes)"); plt.ylabel("Price index"); plt.legend(); done("scatter.png")
    heat = use.pivot_table("price_index", "district", "month")
    plt.figure(figsize=(6.5, 2.6))
    plt.imshow(heat, cmap="YlGn", aspect="auto"); plt.colorbar(label="Price index")
    plt.yticks(range(len(heat)), heat.index); plt.xticks(range(12), range(1, 13)); plt.xlabel("Month"); done("heat.png")

if __name__ == "__main__":
    raw = make_raw()
    df, log = clean(raw)
    raw.to_csv("raw_sample.csv", index=False)
    df.to_csv("clean_sample.csv", index=False)
    charts(raw, df)
    use = df[~df.outlier]
    m = use.groupby(["crop", "month"]).price_index.mean()
    log["peaks"] = {c: [int(m[c].idxmax()), int(m[c].idxmin())] for c in BASE}
    log["corr"] = {c: round(float(s.arrivals.corr(s.price)), 2) for c, s in use.groupby("crop")}
    json.dump(log, open("summary.json", "w"), indent=1)
    print(json.dumps(log))
