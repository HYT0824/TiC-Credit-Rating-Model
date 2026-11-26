import pandas as pd
import yfinance as yf
import pandas_datareader.data as web
from pathlib import Path

tickers = ['AMZN', 'COST', 'DELL', 'INTU', 'KHC', 'KO', 'ORCL', 'PNC', 'T', 'WMT']
start_date = '2021-01-01'
end_date = '2026-11-01'

# 1. Fetch 5-Year Treasury Rate (DGS5) from FRED
rf_df = web.DataReader('DGS5', 'fred', start_date, end_date)
rf_df['r'] = rf_df['DGS5'].ffill() / 100.0
rf_df.index = pd.to_datetime(rf_df.index).tz_localize(None)

daily_records = []
debt_records = []

for ticker in tickers:
    tk = yf.Ticker(ticker)
    
    # File 1: Daily Stock Price & Shares Outstanding
    hist = tk.history(start=start_date, end=end_date, auto_adjust=True)
    hist.index = pd.to_datetime(hist.index).tz_localize(None)
    shares = tk.info.get('sharesOutstanding')
    
    df_stock = pd.DataFrame({
        'Date': hist.index,
        'Ticker': ticker,
        'Adj_Close': hist['Close'].values,
        'Shares_Outstanding': shares
    })
    df_stock = df_stock.merge(rf_df[['r']], left_on='Date', right_index=True, how='left')
    df_stock['r'] = df_stock['r'].ffill()
    daily_records.append(df_stock)
    
    # File 2: Quarterly Debt Data
    bs = tk.quarterly_balance_sheet.T
    bs.index = pd.to_datetime(bs.index).tz_localize(None)
    
    st_debt = bs.get('Current Debt', pd.Series(0, index=bs.index)).fillna(0)
    lt_debt = bs.get('Long Term Debt', pd.Series(0, index=bs.index)).fillna(0)
    tot_debt = bs.get('Total Debt', st_debt + lt_debt).fillna(st_debt + lt_debt)
    
    df_debt = pd.DataFrame({
        'Quarter_End': bs.index,
        'Ticker': ticker,
        'Short_Term_Debt': st_debt.values,
        'Long_Term_Debt': lt_debt.values,
        'Total_Debt': tot_debt.values
    })
    debt_records.append(df_debt)

file1_daily = pd.concat(daily_records, ignore_index=True)
file2_debt = pd.concat(debt_records, ignore_index=True)

data_dir = Path(__file__).resolve().parent / 'data'
data_dir.mkdir(parents=True, exist_ok=True)

file1_daily.to_csv(data_dir / 'file1_daily_market_rates.csv', index=False)
file2_debt.to_csv(data_dir / 'file2_quarterly_debt.csv', index=False)
print("Saved File 1 and File 2 successfully!")


print(file1_daily.describe())
print(file2_debt.describe())