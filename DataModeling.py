from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm


T = 3.0
TRADING_DAYS = 250

project_dir = Path(__file__).resolve().parent
data_dir = project_dir / 'data'
processed_file = data_dir / 'step3_em_processed.csv'
result_file = data_dir / 'step4_calculation_results.csv'

df = pd.read_csv(processed_file)
df['Date'] = pd.to_datetime(df['Date'])
df['Quarter_End'] = pd.to_datetime(df['Quarter_End'])

# The default barrier must be positive for the BSM-style distance-to-default formulas.
valid = (
    df['Asset_Value'].gt(0)
    & df['D'].gt(0)
    & df['Asset_Volatility'].gt(0)
)

asset = df['Asset_Value']
barrier = df['D']
sigma = df['Asset_Volatility']
eta = df['Asset_Return']
risk_free = df['r']

asset_to_barrier = np.where(valid, asset / barrier, np.nan)
log_asset_to_barrier = np.log(asset_to_barrier)

df['Sigma_A'] = sigma
df['Eta_A'] = eta
df['DD'] = np.where(
    valid,
    (log_asset_to_barrier + (eta - 0.5 * sigma**2) * T)
    / (sigma * np.sqrt(T)),
    np.nan
)
df['PIT_PD'] = np.where(valid, norm.cdf(-df['DD']), np.nan)

df['TiC'] = np.where(
    valid,
    sigma**2 / log_asset_to_barrier**2,
    np.nan
)
df['TiC_Score'] = df['TiC'] * 100

df['DD_TTC'] = np.where(
    valid,
    (log_asset_to_barrier + (risk_free - 0.5 * sigma**2) * T)
    / (sigma * np.sqrt(T)),
    np.nan
)
df['TTC_PD'] = np.where(valid, norm.cdf(-df['DD_TTC']), np.nan)

df.to_csv(result_file, index=False)
print(f"Saved all calculation results to '{result_file}'.")
