import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import norm

# ==============================================================================
# 1. CONFIGURATION & EXACT TiC MAPPING TABLE (FROM TiCMapping.jpg)
# ==============================================================================
MATURITY_T = 3.0

# Exact 80-row lookup table: (TiC, PD, Rating)
TIC_MAPPING_DATA = [
    (0.020, 0.0002, 'AA+'),   (0.045, 0.0004, 'AA'),    (0.070, 0.0009, 'A'),     (0.095, 0.0017, 'BBB+'),
    (0.120, 0.0029, 'BBB'),   (0.145, 0.0043, 'BBB-'),  (0.170, 0.0059, 'BB+'),   (0.195, 0.0078, 'BB'),
    (0.220, 0.0099, 'BB'),    (0.245, 0.0121, 'BB'),    (0.270, 0.0146, 'BB'),    (0.295, 0.0172, 'BB-'),
    (0.320, 0.0199, 'BB-'),   (0.345, 0.0227, 'BB-'),   (0.370, 0.0256, 'BB-'),   (0.395, 0.0287, 'B+'),
    (0.420, 0.0318, 'B+'),    (0.445, 0.0350, 'B+'),    (0.470, 0.0383, 'B'),     (0.495, 0.0417, 'B'),
    (0.520, 0.0451, 'B'),     (0.545, 0.0486, 'B'),     (0.570, 0.0522, 'B'),     (0.595, 0.0558, 'B'),
    (0.620, 0.0594, 'B'),     (0.645, 0.0631, 'B-'),    (0.670, 0.0669, 'B-'),    (0.695, 0.0707, 'B-'),
    (0.720, 0.0746, 'B-'),    (0.745, 0.0786, 'B-'),    (0.770, 0.0826, 'B-'),    (0.795, 0.0866, 'B-'),
    (0.820, 0.0908, 'B-'),    (0.845, 0.0950, 'CCC+'),  (0.870, 0.0993, 'CCC+'),  (0.895, 0.1037, 'CCC+'),
    (0.920, 0.1082, 'CCC+'),  (0.945, 0.1128, 'CCC+'),  (0.970, 0.1175, 'CCC+'),  (0.995, 0.1223, 'CCC+'),
    (1.000, 0.1233, 'CCC+'),  (1.020, 0.1273, 'CCC'),   (1.025, 0.1283, 'CCC'),   (1.050, 0.1335, 'CCC'),
    (1.075, 0.1389, 'CCC'),   (1.100, 0.1445, 'CCC'),   (1.125, 0.1503, 'CCC'),   (1.150, 0.1564, 'CCC'),
    (1.175, 0.1627, 'CCC-'),  (1.200, 0.1694, 'CCC-'),  (1.225, 0.1765, 'CCC-'),  (1.250, 0.1840, 'CCC-'),
    (1.275, 0.1920, 'CC+'),   (1.300, 0.2005, 'CC+'),   (1.325, 0.2096, 'CC+'),   (1.350, 0.2194, 'CC+'),
    (1.375, 0.2300, 'CC'),    (1.400, 0.2415, 'CC'),    (1.425, 0.2540, 'CC'),    (1.450, 0.2677, 'CC-'),
    (1.475, 0.2827, 'CC-'),   (1.500, 0.2992, 'C+'),    (1.525, 0.3174, 'C+'),    (1.550, 0.3376, 'C'),
    (1.575, 0.3599, 'C-'),    (1.600, 0.3848, 'D'),     (1.625, 0.4124, 'D'),     (1.650, 0.4432, 'D'),
    (1.675, 0.4773, 'D'),     (1.700, 0.5150, 'D'),     (1.725, 0.5564, 'D'),     (1.750, 0.6015, 'D'),
    (1.775, 0.6500, 'D'),     (1.800, 0.7012, 'D'),     (1.825, 0.7539, 'D'),     (1.850, 0.8063, 'D'),
    (1.875, 0.8563, 'D'),     (1.900, 0.9011, 'D'),     (1.925, 0.9382, 'D'),     (1.950, 0.9660, 'D'),
    (1.975, 0.9841, 'D'),     (2.000, 0.9940, 'D')
]

tic_lookup_df = (
    pd.DataFrame(TIC_MAPPING_DATA, columns=['TiC_Grid', 'TTC_PD', 'SP_Rating'])
    .sort_values('TiC_Grid')
    .reset_index(drop=True)
)


# ==============================================================================
# 2. COMPUTE DD, EDF (PIT PD), TiC, AND MERGE S&P TTC PD & RATING
# ==============================================================================
def compute_and_map_tic(df, T=MATURITY_T):
    df = df.copy()
    A_t = df['Asset_Value']
    D_t = df['D']
    sigma_A = df['Asset_Volatility']
    eta_A = df['Return_on_Asset']

    # Leverage cushion ln(A_t / D_t)
    log_leverage = np.log(A_t / D_t)

    # 1. Distance-to-Default (DD) & Point-in-Time PD (EDF)
    df['DD'] = (log_leverage + (eta_A - 0.5 * sigma_A**2) * T) / (sigma_A * np.sqrt(T))
    df['EDF_PIT_PD'] = norm.cdf(-df['DD'])

    # 2. Structural TiC & TiC Score (100 * TiC)
    df['TiC'] = (sigma_A**2) / (log_leverage**2)
    df['TiC_Score'] = 100.0 * df['TiC']

    # 3. Merge TiC into S&P TTC PD and S&P Rating via nearest table grid value
    df['orig_idx'] = np.arange(len(df))
    df_sorted = df.sort_values('TiC').reset_index(drop=True)

    merged_df = pd.merge_asof(
        df_sorted,
        tic_lookup_df,
        left_on='TiC',
        right_on='TiC_Grid',
        direction='nearest'
    )

    # Restore original Ticker + Date chronological order and drop helper columns
    merged_df = (
        merged_df.sort_values('orig_idx')
        .drop(columns=['orig_idx', 'TiC_Grid'])
        .reset_index(drop=True)
    )
    return merged_df


# ==============================================================================
# 3. EXECUTION PIPELINE -> EXPORT 'credit rating data.csv'
# ==============================================================================
if __name__ == '__main__':
    data_dir = Path(__file__).resolve().parent / 'data'
    step3_path = data_dir / 'step3_em_results.csv'

    if not step3_path.exists():
        raise FileNotFoundError(f"Missing {step3_path}. Please run DataProcessing.py first.")

    em_df = pd.read_csv(step3_path)
    em_df['Date'] = pd.to_datetime(em_df['Date'])

    credit_rating_df = compute_and_map_tic(em_df, T=MATURITY_T)

    # Save merged dataset to 'data/credit rating data.csv'
    output_path = data_dir / 'credit rating data.csv'
    credit_rating_df.to_csv(output_path, index=False)
    print(f"Saved merged dataset to '{output_path}'.")

    # Display latest-date summary across all target companies
    latest_summary = credit_rating_df.sort_values('Date').groupby('Ticker').last().reset_index()[[
        'Ticker', 'Date', 'Asset_Value', 'Asset_Volatility', 'Return_on_Asset',
        'DD', 'EDF_PIT_PD', 'TiC', 'TiC_Score', 'TTC_PD', 'SP_Rating'
    ]]

    print("\n=== LATEST CREDIT RATING SUMMARY (TiC -> S&P TTC PD & RATING) ===")
    print(latest_summary.to_string(index=False, formatters={
        'Asset_Value': '{:,.0f}'.format,
        'Asset_Volatility': '{:.2%}'.format,
        'Return_on_Asset': '{:.2%}'.format,
        'DD': '{:.2f}'.format,
        'EDF_PIT_PD': '{:.4%}'.format,
        'TiC': '{:.5f}'.format,
        'TiC_Score': '{:.2f}'.format,
        'TTC_PD': '{:.2%}'.format
    }))