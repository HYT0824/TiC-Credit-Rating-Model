import numpy as np
import pandas as pd
from scipy.stats import norm
from scipy.optimize import brentq
from pathlib import Path

# ==========================================
# LOAD & MERGE DAILY + QUARTERLY DATA
# ==========================================
data_dir = Path(__file__).resolve().parent / 'data'
file1 = pd.read_csv(data_dir / 'file1_daily_market_rates.csv')
file2 = pd.read_csv(data_dir / 'file2_quarterly_debt.csv')

file1['Date'] = pd.to_datetime(file1['Date'])
file2['Quarter_End'] = pd.to_datetime(file2['Quarter_End'])

# Use Total Debt when nonzero; otherwise estimate D from debt components.
has_total_debt = file2['Total_Debt'].fillna(0) != 0
file2['D'] = np.where(
    has_total_debt,
    file2['Total_Debt'].fillna(0),
    file2['Short_Term_Debt'].fillna(0) + 0.5 * file2['Long_Term_Debt'].fillna(0)
)

# Sort by date as required by merge_asof
file1 = file1.sort_values(['Date', 'Ticker']).reset_index(drop=True)
file2 = file2.sort_values(['Quarter_End', 'Ticker']).reset_index(drop=True)

# Map each daily trading record to the most recent quarter-end debt
merged_df = pd.merge_asof(
    file1,
    file2[['Quarter_End', 'Ticker', 'Short_Term_Debt', 'Long_Term_Debt', 'Total_Debt', 'D']],
    left_on='Date',
    right_on='Quarter_End',
    by='Ticker',
    direction='backward'
)

# Drop early dates before the first available quarterly balance sheet and derive daily Equity
merged_df = merged_df.dropna(subset=['D', 'Adj_Close', 'Shares_Outstanding', 'r']).copy()
merged_df['Equity'] = merged_df['Adj_Close'] * merged_df['Shares_Outstanding']

# Print the first two merged rows for each ticker
first_two_per_ticker = (
    merged_df.sort_values(['Ticker', 'Date'])
             .groupby('Ticker', sort=True)
             .head(2)
)

print(first_two_per_ticker.to_string(index=False))
