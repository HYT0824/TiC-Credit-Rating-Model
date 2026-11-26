import runpy
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from scipy.optimize import brentq


# ==========================================
# 2. BLACK-SCHOLES-MERTON EQUITY FUNCTION
# ==========================================
def bsm_equity_residual(A, E, D, r, sigma_A, T=3.0):
    """
    Returns BSM Call Value minus Observed Equity:
    f(A) = A * N(d1) - D * exp(-r * T) * N(d2) - E
    """
    if D <= 1e-6:
        return A - E
    if A <= 1e-6:
        return -E
    d1 = (np.log(A / D) + (r + 0.5 * sigma_A**2) * T) / (sigma_A * np.sqrt(T))
    d2 = d1 - sigma_A * np.sqrt(T)
    return A * norm.cdf(d1) - D * np.exp(-r * T) * norm.cdf(d2) - E


# ==========================================
# 3. EM ALGORITHM FOR A SINGLE COMPANY
# ==========================================
def run_em_algorithm(df_company, T=3.0, trading_days=250, tol=1e-5, max_iter=100):
    df = df_company.sort_values('Date').copy().reset_index(drop=True)
    
    # Step 3a: Initialize Asset Volatility (sigma_A^(0)) from Equity Volatility
    log_ret_E = np.log(df['Equity'] / df['Equity'].shift(1)).dropna()
    sigma_E = log_ret_E.std(ddof=1) * np.sqrt(trading_days)
    sigma_A = sigma_E * (df['Equity'].mean() / (df['Equity'].mean() + df['D'].mean()))
    
    print(f"\n--- Running EM for {df['Ticker'].iloc[0]} ---")
    print(f"Initial sigma_E: {sigma_E:.4%}, Initial sigma_A: {sigma_A:.4%}")
    
    for iteration in range(1, max_iter + 1):
        # E-STEP: Solve for daily Market Value of Assets (A_t) given current sigma_A
        A_daily = np.zeros(len(df))
        for i in range(len(df)):
            E_t = df.loc[i, 'Equity']
            D_t = df.loc[i, 'D']
            r_t = df.loc[i, 'r']
            
            # Bracket search between near-zero and 20x (E + D)
            try:
                A_t = brentq(
                    bsm_equity_residual,
                    a=1e-3,
                    b=(E_t + D_t) * 20.0,
                    args=(E_t, D_t, r_t, sigma_A, T)
                )
            except ValueError:
                # Fallback approximation if extreme parameters occur
                A_t = E_t + D_t * np.exp(-r_t * T)
            A_daily[i] = A_t
            
        df['Asset_Value'] = A_daily
        
        # M-STEP: Re-estimate annualized Asset Volatility from daily asset log-returns
        log_ret_A = np.log(df['Asset_Value'] / df['Asset_Value'].shift(1)).dropna()
        new_sigma_A = log_ret_A.std(ddof=1) * np.sqrt(trading_days)
        
        print(f"Iteration [{iteration}]: Asset Volatility = {new_sigma_A:.4%}")
        
        # Check convergence
        if abs(new_sigma_A - sigma_A) < tol:
            sigma_A = new_sigma_A
            break
        sigma_A = new_sigma_A

    # Final Asset Return (eta_A) using 250 trading days
    log_ret_A = np.log(df['Asset_Value'] / df['Asset_Value'].shift(1)).dropna()
    eta_A = log_ret_A.mean() * trading_days + 0.5 * (sigma_A**2)
    
    df['Asset_Volatility'] = sigma_A
    df['Asset_Return'] = eta_A
    
    print(f"Converged -> sigma_A: {sigma_A:.4%}, eta_A: {eta_A:.4%}")
    return df


# ==========================================
# 4. RUN ACROSS ALL 10 TARGET COMPANIES
# ==========================================
project_dir = Path(__file__).resolve().parent
summary = runpy.run_path(str(project_dir / 'DataSummary.py'))
merged_df = summary['merged_df']

results = []
for ticker, group in merged_df.groupby('Ticker'):
    processed_company = run_em_algorithm(group, T=3.0, trading_days=250)
    results.append(processed_company)

em_output_df = pd.concat(results, ignore_index=True)
data_dir = project_dir / 'data'
data_dir.mkdir(parents=True, exist_ok=True)
em_output_df.to_csv(data_dir / 'step3_em_processed.csv', index=False)
print("\nSaved Step 3 output to 'data/step3_em_processed.csv'.")