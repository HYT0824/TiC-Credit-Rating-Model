import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import norm
from scipy.optimize import brentq

# ==============================================================================
# 1. CONFIGURATION & TARGET COMPANIES
# ==============================================================================
TARGET_TICKERS = ['AMZN', 'COST', 'DELL', 'INTU', 'KHC', 'KO', 'ORCL', 'PNC', 'T', 'WMT']
TRADING_DAYS = 250   # Trading days per year
MATURITY_T = 3.0     # Maturity horizon in years (T = 3.0)
TOLERANCE = 1e-6     # EM convergence tolerance
MAX_ITER = 100       # Maximum EM iterations


# ==============================================================================
# 2. BLACK-SCHOLES-MERTON EQUATION & EM SOLVER
# ==============================================================================
def merton_equity_residual(A, E, D, r, sigma_A, T):
    """Black-Scholes-Merton call option pricing residual: E_model - E_market = 0."""
    if A <= 1e-6:
        return -E
    d1 = (np.log(A / D) + (r + 0.5 * sigma_A**2) * T) / (sigma_A * np.sqrt(T))
    d2 = d1 - sigma_A * np.sqrt(T)
    return A * norm.cdf(d1) - D * np.exp(-r * T) * norm.cdf(d2) - E


def run_em_algorithm(df_company, T=MATURITY_T, trading_days=TRADING_DAYS, tol=TOLERANCE, max_iter=MAX_ITER):
    """
    Runs the EM algorithm for a single company:
      - E-Step: Solves for daily Market Value of Assets (A_t)
      - M-Step: Updates annualized Asset Volatility (sigma_A) and Asset Drift (eta_A)
    """
    df = df_company.sort_values('Date').copy().reset_index(drop=True)
    ticker = df['Ticker'].iloc[0]

    # Initialize sigma_A^(0) from observed equity volatility scaled by leverage
    log_ret_E = np.log(df['Equity'] / df['Equity'].shift(1)).dropna()
    sigma_E = log_ret_E.std(ddof=1) * np.sqrt(trading_days)
    sigma_A = sigma_E * (df['Equity'].mean() / (df['Equity'].mean() + df['D'].mean()))

    eta_A = np.nan
    for iteration in range(1, max_iter + 1):
        # E-Step: Solve daily A_t holding sigma_A fixed
        asset_values = np.zeros(len(df))
        for i in range(len(df)):
            E_t = df.loc[i, 'Equity']
            D_t = df.loc[i, 'D']
            r_t = df.loc[i, 'r']
            try:
                asset_values[i] = brentq(
                    merton_equity_residual,
                    a=1e-3,
                    b=(E_t + D_t) * 20.0,
                    args=(E_t, D_t, r_t, sigma_A, T)
                )
            except ValueError:
                asset_values[i] = E_t + D_t * np.exp(-r_t * T)

        df['Asset_Value'] = asset_values

        # M-Step: Update sigma_A and eta_A from daily log asset returns
        log_ret_A = np.log(df['Asset_Value'] / df['Asset_Value'].shift(1)).dropna()
        new_sigma_A = log_ret_A.std(ddof=1) * np.sqrt(trading_days)
        eta_A = log_ret_A.mean() * trading_days + 0.5 * (new_sigma_A**2)

        if abs(new_sigma_A - sigma_A) < tol:
            sigma_A = new_sigma_A
            print(f"[{ticker:4s}] Converged in {iteration} iterations | sigma_A = {sigma_A:.4%} | eta_A = {eta_A:.4%}")
            break
        sigma_A = new_sigma_A

    df['Stock_Volatility'] = sigma_E
    df['Asset_Volatility'] = sigma_A
    df['Return_on_Asset'] = eta_A
    return df


# ==============================================================================
# 3. EXECUTION PIPELINE (LOAD RAW CSVs -> RUN EM -> SAVE STEP 3 OUTPUT)
# ==============================================================================
if __name__ == '__main__':
    data_dir = Path(__file__).resolve().parent / 'data'
    file1 = pd.read_csv(data_dir / 'file1_daily_market_rates.csv')
    file2 = pd.read_csv(data_dir / 'file2_quarterly_debt.csv')

    # Filter strictly to the 10 target companies
    file1 = file1[file1['Ticker'].isin(TARGET_TICKERS)].copy()
    file2 = file2[file2['Ticker'].isin(TARGET_TICKERS)].copy()

    file1['Date'] = pd.to_datetime(file1['Date'])
    file2['Quarter_End'] = pd.to_datetime(file2['Quarter_End'])

    # Use Total Debt when available; otherwise estimate D from debt components.
    has_total_debt = file2['Total_Debt'].fillna(0) != 0
    file2['D'] = np.where(
        has_total_debt,
        file2['Total_Debt'].fillna(0),
        file2['Short_Term_Debt'].fillna(0) + 0.5 * file2['Long_Term_Debt'].fillna(0)
    )

    file1 = file1.sort_values(['Date', 'Ticker']).reset_index(drop=True)
    file2 = file2.sort_values(['Quarter_End', 'Ticker']).reset_index(drop=True)

    df_merged = pd.merge_asof(
        file1,
        file2[['Quarter_End', 'Ticker', 'D']],
        left_on='Date',
        right_on='Quarter_End',
        by='Ticker',
        direction='backward'
    ).dropna(subset=['D', 'Adj_Close', 'Shares_Outstanding', 'r']).copy()

    df_merged = df_merged[df_merged['D'] > 0].copy()
    df_merged['Equity'] = df_merged['Adj_Close'] * df_merged['Shares_Outstanding']

    results = []
    for ticker in TARGET_TICKERS:
        group = df_merged[df_merged['Ticker'] == ticker]
        if group.empty:
            print(f"Warning: No valid merged data for {ticker}")
            continue
        results.append(run_em_algorithm(group))

    em_df = pd.concat(results, ignore_index=True)
    em_df.to_csv(data_dir / 'step3_em_results.csv', index=False)
    print("\nSaved Step 3 EM output to 'data/step3_em_results.csv'.")