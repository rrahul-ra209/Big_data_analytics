import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load the dataset
df = pd.read_csv("FB_stock_history.csv")

# Display the first five rows
print("First Five Rows:")
print(df.head())

# Display dataset dimensions
print("\nDataset Shape:")
print(df.shape)

# Display column names
print("\nColumn Names:")
print(df.columns.tolist())

# Display dataset information
print("\nDataset Information:")
df.info()
# 1.2 Data Quality Checks

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Total missing values
print("\nTotal Missing Values:")
print(df.isnull().sum().sum())

# Check duplicate records
print("\nDuplicate Records:")
print(df.duplicated().sum())
# Convert Date into datetime format
df['Date'] = pd.to_datetime(df['Date'])

# Check date range
print("\nStart Date:", df['Date'].min())
print("End Date:", df['Date'].max())

# Check duplicate dates
print("\nDuplicate Dates:")
print(df['Date'].duplicated().sum())

# Check gaps between trading dates
date_gaps = df['Date'].sort_values().diff()

print("\nDate Gaps:")
print(date_gaps.value_counts())
# Select numerical columns
numeric_data = df.select_dtypes(include=np.number)

# Calculate IQR
Q1 = numeric_data.quantile(0.25)
Q3 = numeric_data.quantile(0.75)
IQR = Q3 - Q1

# Detect potential outliers
outliers = (
    (numeric_data < (Q1 - 1.5 * IQR)) |
    (numeric_data > (Q3 + 1.5 * IQR))
)

print("\nPotential Outliers:")
print(outliers.sum())


# 1.3 Descriptive Statistics

# Select numerical columns
numeric_data = df.select_dtypes(include=np.number)

# Generate descriptive statistics
print("\nDescriptive Statistics:")
print(numeric_data.describe().round(2).T)

# Calculate skewness
print("\nSkewness:")
print(numeric_data.skew().round(2))

# Calculate median
print("\nMedian:")
print(numeric_data.median().round(2))
plt.figure(figsize=(10, 5))

sns.histplot(df['Close'], bins=40, kde=True,
             color='steelblue')

plt.axvline(df['Close'].mean(), color='red',
            linestyle='--', label='Mean')

plt.axvline(df['Close'].median(), color='green',
            linestyle='--', label='Median')

plt.title('Distribution of Facebook Closing Stock Prices')
plt.xlabel('Closing Price (USD)')
plt.ylabel('Frequency')
plt.legend()
plt.tight_layout()
plt.show()
plt.figure(figsize=(10, 6))

sns.boxplot(data=df[['Open', 'High', 'Low',
                     'Close', 'Adj Close']])

plt.title('Statistical Distribution of Facebook Stock Prices')
plt.xlabel('Stock Price Variables')
plt.ylabel('Stock Price (USD)')
plt.tight_layout()
plt.show()
# 1.4 Exploratory Visualisations

df['Date'] = pd.to_datetime(df['Date'])
df = df.sort_values('Date')

sns.set_theme(style="whitegrid")
plt.figure(figsize=(12, 6))

plt.plot(df['Date'], df['Close'], color='royalblue')

plt.title('Facebook Closing Stock Price Over Time')
plt.xlabel('Year')
plt.ylabel('Closing Price (USD)')
plt.tight_layout()
plt.show()
plt.figure(figsize=(12, 6))

plt.plot(df['Date'], df['Volume'], color='purple')

plt.title('Facebook Trading Volume Over Time')
plt.xlabel('Year')
plt.ylabel('Trading Volume')
plt.tight_layout()
plt.show()
df['Daily_Return'] = df['Adj Close'].pct_change() * 100

plt.figure(figsize=(10, 6))

sns.histplot(df['Daily_Return'].dropna(),
             bins=80, kde=True, color='teal')

plt.axvline(0, color='red', linestyle='--')

plt.title('Distribution of Facebook Daily Returns')
plt.xlabel('Daily Return (%)')
plt.ylabel('Frequency')
plt.tight_layout()
plt.show()
df['MA50'] = df['Close'].rolling(window=50).mean()
df['MA200'] = df['Close'].rolling(window=200).mean()

plt.figure(figsize=(12, 6))

plt.plot(df['Date'], df['Close'],
         label='Closing Price', alpha=0.5)

plt.plot(df['Date'], df['MA50'],
         label='50-Day Moving Average', color='orange')

plt.plot(df['Date'], df['MA200'],
         label='200-Day Moving Average', color='red')

plt.title('Facebook Stock Moving Average Analysis')
plt.xlabel('Year')
plt.ylabel('Stock Price (USD)')
plt.legend()
plt.tight_layout()
plt.show()
columns = ['Open', 'High', 'Low', 'Close',
           'Adj Close', 'Volume']

correlation = df[columns].corr()

plt.figure(figsize=(10, 7))

sns.heatmap(correlation, annot=True,
            cmap='coolwarm', fmt='.2f',
            vmin=-1, vmax=1)

plt.title('Correlation Heatmap of Facebook Stock Variables')
plt.tight_layout()
plt.show()