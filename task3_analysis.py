
# ==========================================================
# LD7186 - BIG DATA ANALYTICS
# TASK 3 - SOLUTION DEVELOPMENT
# ==========================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from pathlib import Path

# Graph settings
sns.set_theme(style="whitegrid")
plt.rcParams["figure.figsize"] = (12, 6)

output = Path("task3_outputs")
output.mkdir(exist_ok=True)
image_output = Path("output/images")
image_output.mkdir(parents=True, exist_ok=True)

def save_graph(filename):
    plt.tight_layout()
    plt.savefig(image_output / filename, dpi=300)
    plt.show()
    plt.close()


# ==========================================================
# 3.1 DATA PRE-PROCESSING
# ==========================================================

print("\n========== 3.1 DATA PRE-PROCESSING ==========")

df = pd.read_csv("FB_stock_history.csv")

# Original dataset
print("\nOriginal dataset shape:", df.shape)

print("\nOriginal dataset:")
print(df.head())

print("\nOriginal data types:")
print(df.dtypes)

print("\nOriginal missing values:")
print(df.isnull().sum())

print("\nOriginal duplicate records:")
print(df.duplicated().sum())

# Convert Date column
df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

# Convert numerical columns
numeric_columns = [
    "Adj Close", "Close", "High",
    "Low", "Open", "Volume"
]

for column in numeric_columns:
    df[column] = pd.to_numeric(
        df[column], errors="coerce"
    )

# Validate original fields before proceeding
print("\nMissing values after conversion:")
print(df.isnull().sum())

if df.isnull().any().any():
    raise ValueError("Investigate missing or invalid values.")

# Remove exact duplicate records
df = df.drop_duplicates()

# Check duplicate trading dates
if df["Date"].duplicated().any():
    raise ValueError("Investigate duplicate trading dates.")

# Arrange data chronologically
df = df.sort_values("Date").reset_index(drop=True)

# Validate prices and volume
if (df[numeric_columns[:-1]] <= 0).any().any():
    raise ValueError("Invalid stock price detected.")

if (df["Volume"] < 0).any():
    raise ValueError("Invalid trading volume detected.")

# Identify potential outliers using IQR
print("\nPotential outliers using IQR:")

for column in numeric_columns:

    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)

    IQR = Q3 - Q1

    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR

    outliers = df[
        (df[column] < lower) |
        (df[column] > upper)
    ]

    print(column, ":", len(outliers))

# Retain valid extreme market observations

# Feature engineering
df["Daily_Return"] = (
    df["Adj Close"].pct_change(fill_method=None) * 100
)

df["Absolute_Return"] = df["Daily_Return"].abs()

df["Year"] = df["Date"].dt.year
df["Month"] = df["Date"].dt.month

df["MA_50"] = df["Close"].rolling(50).mean()
df["MA_200"] = df["Close"].rolling(200).mean()

df["Volatility_30"] = (
    df["Daily_Return"].rolling(30).std()
)

# Final dataset validation
print("\nProcessed dataset shape:", df.shape)

print("\nProcessed data types:")
print(df.dtypes)

print("\nProcessed missing values:")
print(df.isnull().sum())

print("\nProcessed duplicate records:")
print(df.duplicated().sum())

print("\nValid daily returns:")
print(df["Daily_Return"].count())

print("\nProcessed dataset:")
print(df.tail().to_string(index=False))

# Save processed dataset
df.to_csv(
    output / "FB_stock_processed.csv",
    index=False
)


# ==========================================================
# 3.2 GENERAL ANALYSIS OF THE DATASET
# ==========================================================

print("\n========== 3.2 GENERAL ANALYSIS ==========")

print("\nDescriptive statistics:")
print(df[numeric_columns].describe())

print("\nDaily return statistics:")
print(df["Daily_Return"].describe())

print("\nAverage daily return:",
      df["Daily_Return"].mean())

print("Maximum daily return:",
      df["Daily_Return"].max())

print("Minimum daily return:",
      df["Daily_Return"].min())

print("Daily return standard deviation:",
      df["Daily_Return"].std())

print("Average trading volume:",
      df["Volume"].mean())

# Graph 1: Daily return distribution
plt.figure()

sns.histplot(
    df["Daily_Return"].dropna(),
    bins=60,
    kde=True,
    color="steelblue"
)

plt.title("Distribution of Daily Stock Returns")
plt.xlabel("Daily Return (%)")
plt.ylabel("Frequency")

save_graph("01_daily_return_distribution.png")


# Graph 2: Rolling volatility
plt.figure()

plt.plot(
    df["Date"],
    df["Volatility_30"],
    color="darkorange"
)

plt.title("30-Trading-Day Rolling Volatility")
plt.xlabel("Date")
plt.ylabel("Daily Return Standard Deviation (%)")

save_graph("02_rolling_volatility.png")


# ==========================================================
# 3.3 RQ1 - HISTORICAL STOCK PRICE TRENDS
# ==========================================================

print("\n========== 3.3 RQ1: PRICE TRENDS ==========")

# Annual average closing price
annual_price = df.groupby("Year")["Close"].agg(
    ["mean", "min", "max", "first", "last", "count"]
)

print("\nAnnual closing price statistics:")
print(annual_price.round(2))

# Overall price growth
first_price = df["Close"].iloc[0]
last_price = df["Close"].iloc[-1]

growth = (
    (last_price - first_price) / first_price
) * 100

print("\nInitial closing price:", first_price)
print("Final closing price:", last_price)
print("Overall price growth (%):", round(growth, 2))

# Annual percentage price change
annual_price["Price_Change_Percent"] = (
    (annual_price["last"] - annual_price["first"])
    / annual_price["first"]
) * 100

print("\nWithin-year percentage price change:")
print(annual_price["Price_Change_Percent"].round(2))

annual_price.to_csv(output / "RQ1_annual_prices.csv")

# Graph 3: Annual average closing price
plt.figure()

plt.plot(
    annual_price.index,
    annual_price["mean"],
    marker="o",
    color="royalblue"
)

plt.title("Annual Average Closing Stock Price")
plt.xlabel("Year")
plt.ylabel("Average Closing Price (USD)")
plt.xticks(annual_price.index, rotation=45)

save_graph("03_annual_closing_price.png")


# Graph 4: Moving averages
plt.figure(figsize=(14, 7))

plt.plot(
    df["Date"],
    df["Close"],
    label="Closing Price",
    alpha=0.5
)

plt.plot(
    df["Date"],
    df["MA_50"],
    label="50-Day Moving Average",
    color="orange"
)

plt.plot(
    df["Date"],
    df["MA_200"],
    label="200-Day Moving Average",
    color="green"
)

plt.title("Historical Stock Price and Moving Averages")
plt.xlabel("Date")
plt.ylabel("Stock Price (USD)")
plt.legend()

save_graph("04_moving_averages.png")


# ==========================================================
# 3.4 RQ2 - TRADING VOLUME AND DAILY RETURNS
# ==========================================================

print("\n========== 3.4 RQ2: CORRELATION ==========")

correlation_data = df[
    ["Volume", "Absolute_Return"]
].dropna()

# Spearman correlation
rho, correlation_p = stats.spearmanr(
    correlation_data["Volume"],
    correlation_data["Absolute_Return"]
)

print("\nNumber of observations:",
      len(correlation_data))

print("Spearman correlation coefficient:",
      round(rho, 4))

print("Spearman p-value:",
      f"{correlation_p:.6e}")

# Direction of relationship
if rho > 0:
    print("Relationship direction: Positive")
elif rho < 0:
    print("Relationship direction: Negative")
else:
    print("Relationship direction: None")

# Descriptive strength categories
absolute_rho = abs(rho)

if absolute_rho < 0.20:
    strength = "Very weak"
elif absolute_rho < 0.40:
    strength = "Weak"
elif absolute_rho < 0.60:
    strength = "Moderate"
elif absolute_rho < 0.80:
    strength = "Strong"
else:
    strength = "Very strong"

print("Correlation strength:", strength)

if correlation_p < 0.05:
    print("Nominally statistically significant.")
else:
    print("Not statistically significant.")

# Graph 5: Scatter plot
plt.figure()

sns.scatterplot(
    data=correlation_data,
    x="Volume",
    y="Absolute_Return",
    alpha=0.4,
    color="royalblue"
)

plt.title("Trading Volume vs Absolute Daily Returns")
plt.xlabel("Trading Volume")
plt.ylabel("Absolute Daily Return (%)")

save_graph("05_volume_return_correlation.png")


# ==========================================================
# 3.5 RQ3 - ANNUAL STOCK MARKET VOLATILITY
# ==========================================================

print("\n========== 3.5 RQ3: ANNUAL VOLATILITY ==========")

annual_volatility = df.groupby("Year")[
    "Daily_Return"
].agg(["count", "mean", "std", "var"])

annual_volatility.columns = [
    "Observations",
    "Mean_Return",
    "Volatility",
    "Variance"
]

print("\nAnnual volatility statistics:")
print(annual_volatility.round(4))

ranked_volatility = annual_volatility.sort_values(
    "Volatility",
    ascending=False
)

print("\nVolatility ranking:")
print(ranked_volatility.round(4))

highest_year = annual_volatility["Volatility"].idxmax()
lowest_year = annual_volatility["Volatility"].idxmin()

print("\nHighest volatility year:", highest_year)

print("Highest volatility:",
      annual_volatility.loc[highest_year, "Volatility"])

print("\nLowest volatility year:", lowest_year)

print("Lowest volatility:",
      annual_volatility.loc[lowest_year, "Volatility"])

annual_volatility.to_csv(
    output / "RQ3_annual_volatility.csv"
)

# Graph 6: Annual volatility
plt.figure(figsize=(13, 6))

colors = [
    "crimson" if year == highest_year else "steelblue"
    for year in annual_volatility.index
]

plt.bar(
    annual_volatility.index.astype(str),
    annual_volatility["Volatility"],
    color=colors
)

plt.title("Annual Stock Market Volatility")
plt.xlabel("Year")
plt.ylabel("Standard Deviation of Daily Returns (%)")
plt.xticks(rotation=45)

save_graph("06_annual_volatility.png")


# ==========================================================
# 3.6 RQ4 - VOLATILITY COMPARISON
# ==========================================================

print("\n========== 3.6 RQ4: VOLATILITY COMPARISON ==========")

# Divide dataset into two periods
group1 = df.loc[
    df["Year"] <= 2021,
    "Daily_Return"
].dropna()

group2 = df.loc[
    df["Year"] >= 2022,
    "Daily_Return"
].dropna()

# Create comparison table
comparison = pd.DataFrame({

    "2012-2021": [
        group1.count(),
        group1.mean(),
        group1.median(),
        group1.std(),
        group1.var(),
        group1.min(),
        group1.max()
    ],

    "2022-April 2026": [
        group2.count(),
        group2.mean(),
        group2.median(),
        group2.std(),
        group2.var(),
        group2.min(),
        group2.max()
    ]

}, index=[
    "Observations",
    "Mean",
    "Median",
    "Standard Deviation",
    "Variance",
    "Minimum",
    "Maximum"
])

print("\nPeriod comparison:")
print(comparison.round(4))

comparison.to_csv(
    output / "RQ4_period_comparison.csv"
)

# Prepare data for visualisation
comparison_data = pd.DataFrame({
    "Daily_Return": pd.concat(
        [group1, group2],
        ignore_index=True
    ),

    "Period": (
        ["2012-2021"] * len(group1) +
        ["2022-April 2026"] * len(group2)
    )
})

# Graph 7: Boxplot comparison
plt.figure()

sns.boxplot(
    data=comparison_data,
    x="Period",
    y="Daily_Return",
    hue="Period",
    palette="Set2",
    legend=False
)

plt.title("Daily Return Distribution by Period")
plt.xlabel("Time Period")
plt.ylabel("Daily Return (%)")

save_graph("07_period_comparison.png")


# ==========================================================
# 3.7 STATISTICAL SIGNIFICANCE TESTING
# ==========================================================

print("\n========== 3.7 HYPOTHESIS TESTING ==========")

alpha = 0.05

print("\nNull Hypothesis (H0):")
print("Daily return variances are equal between periods.")

print("\nAlternative Hypothesis (H1):")
print("Daily return variances differ between periods.")

# Normality assessment
shapiro1 = stats.shapiro(group1)
shapiro2 = stats.shapiro(group2)

print("\nShapiro-Wilk Normality Test")

print("\nPeriod 1:")
print("Statistic:", round(shapiro1.statistic, 6))
print("P-value:", f"{shapiro1.pvalue:.6e}")

print("\nPeriod 2:")
print("Statistic:", round(shapiro2.statistic, 6))
print("P-value:", f"{shapiro2.pvalue:.6e}")

# Graph 8: Q-Q plot for first period
plt.figure()

stats.probplot(group1, dist="norm", plot=plt)

plt.title("Q-Q Plot: Daily Returns (2012-2021)")

save_graph("08_qq_plot_period1.png")


# Graph 9: Q-Q plot for second period
plt.figure()

stats.probplot(group2, dist="norm", plot=plt)

plt.title("Q-Q Plot: Daily Returns (2022-April 2026)")

save_graph("09_qq_plot_period2.png")


# Median-centred Levene's test
test_statistic, p_value = stats.levene(
    group1,
    group2,
    center="median"
)

# Degrees of freedom
df_between = 1
df_within = len(group1) + len(group2) - 2

# Variance ratio
variance_ratio = group2.var() / group1.var()

# Percentage change in standard deviation
volatility_change = (
    (group2.std() - group1.std()) / group1.std()
) * 100

# Hypothesis decision
if p_value < alpha:
    decision = "Reject H0"
    conclusion = (
        "There is evidence of a difference "
        "in daily return variance between periods."
    )
else:
    decision = "Fail to reject H0"
    conclusion = (
        "There is insufficient evidence of a difference "
        "in daily return variance between periods."
    )

print("\n========== HYPOTHESIS TEST RESULTS ==========")

print("Test: Median-centred Levene's test")
print("Significance level:", alpha)
print("Test statistic:", round(test_statistic, 6))
print("Degrees of freedom:", df_between, df_within)
print("P-value:", f"{p_value:.6e}")
print("Period 1 variance:", round(group1.var(), 6))
print("Period 2 variance:", round(group2.var(), 6))
print("Variance ratio:", round(variance_ratio, 4))
print("Volatility change (%):", round(volatility_change, 4))
print("Decision:", decision)
print("Conclusion:", conclusion)

# Save hypothesis test results
test_results = pd.DataFrame({
    "Measure": [
        "Test",
        "Test Statistic",
        "Degrees of Freedom Between",
        "Degrees of Freedom Within",
        "P-value",
        "Significance Level",
        "Period 1 Variance",
        "Period 2 Variance",
        "Variance Ratio",
        "Volatility Change (%)",
        "Decision",
        "Conclusion"
    ],

    "Value": [
        "Median-centred Levene's Test",
        test_statistic,
        df_between,
        df_within,
        p_value,
        alpha,
        group1.var(),
        group2.var(),
        variance_ratio,
        volatility_change,
        decision,
        conclusion
    ]
})

test_results.to_csv(
    output / "hypothesis_test_results.csv",
    index=False
)

print("\nStatistical limitation:")
print(
    "Financial returns may exhibit time dependence "
    "and volatility clustering. Conventional p-values "
    "should therefore be interpreted cautiously."
)

print("\n========== TASK 3 ANALYSIS FINISHED ==========")
print("Graphs saved in:", image_output)
print("CSV outputs saved in:", output)
