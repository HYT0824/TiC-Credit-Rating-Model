from pathlib import Path
import pandas as pd
import yfinance as yf
import pandas_datareader.data as web
from datetime import datetime, timedelta

# 1. Define target companies
TARGET_COMPANIES = [
    "AMZN",  # Amazon.com, Inc.
    "COST",  # Costco Wholesale Corporation
    "DELL",  # Dell Technologies Inc.
    "INTU",  # Intuit Inc.
    "KHC",   # The Kraft Heinz Company
    "KO",    # The Coca-Cola Company
    "ORCL",  # Oracle Corporation
    "PNC",   # The PNC Financial Services Group, Inc.
    "T",     # AT&T Inc.
    "WMT"    # Walmart Inc.
]

"""
    Fetch daily 5-Year Treasury Constant Maturity Rate (DGS5) from FRED.
    Converts percentage yield (e.g., 4.25) into decimal form (0.0425).
    """
def fetch_risk_free_rate(start_date: datetime, end_date: datetime) -> pd.DataFrame:
    print("Fetching 5-Year Treasury Rate (DGS5) from FRED...")
    df_rf = web.DataReader("DGS5", "fred", start_date, end_date)
    df_rf["Risk_Free_Rate_r"] = df_rf["DGS5"].ffill() / 100.0
    return df_rf[["Risk_Free_Rate_r"]].dropna()


"""
    Fetch daily adjusted stock prices, shares outstanding, and quarterly total debt
    for a given ticker, then merge with the daily risk-free rate.
    """
def fetch_company_data(ticker: str, rf_df: pd.DataFrame, start_date: datetime, end_date: datetime) -> pd.DataFrame:
    print(f"Fetching data for {ticker}...")
    stock = yf.Ticker(ticker)

    # A. Daily Adjusted Close Stock Price
    # Note: auto_adjust=True makes 'Close' equal to the Adjusted Close price
    hist = stock.history(start=start_date, end=end_date, auto_adjust=True)[["Close"]].copy()
    hist.index = pd.to_datetime(hist.index).tz_localize(None)
    hist.rename(columns={"Close": "Adj_Close"}, inplace=True)

    # B. Shares Outstanding
    shares = stock.info.get("sharesOutstanding") or stock.fast_info.get("shares")
    if not shares:
        raise ValueError(f"Could not retrieve shares outstanding for {ticker}")

    hist["Shares_Outstanding"] = shares
    # Compute Daily Market Value of Equity: E = Adj_Close * Shares_Outstanding
    hist["Equity_E"] = hist["Adj_Close"] * hist["Shares_Outstanding"]

    # C. Quarterly Debt (Total Debt or Short-Term Debt + Long-Term Debt)
    bs = stock.quarterly_balance_sheet.T.sort_index()
    bs.index = pd.to_datetime(bs.index).tz_localize(None)

    if "Total Debt" in bs.columns:
        debt_series = bs["Total Debt"]
    else:
        st_debt = bs.get("Current Debt", pd.Series(0.0, index=bs.index)).fillna(0.0)
        lt_debt = bs.get("Long Term Debt", pd.Series(0.0, index=bs.index)).fillna(0.0)
        debt_series = st_debt + lt_debt

    debt_df = debt_series.dropna().to_frame(name="Debt_D")

    # D. Merge Daily Stock Data + Risk-Free Rate + Quarterly Debt
    df_merged = hist.join(rf_df, how="inner")
    df_merged = pd.merge_asof(
        df_merged.sort_index(),
        debt_df.sort_index(),
        left_index=True,
        right_index=True,
        direction="backward"
    )
    # Backfill earliest trading days prior to the oldest reported quarter in Yahoo Finance
    df_merged["Debt_D"] = df_merged["Debt_D"].bfill()
    df_merged["Ticker"] = ticker

    return df_merged.reset_index().rename(columns={"index": "Date"})


def main():
    # Resolve outputs relative to this script, not the process working directory.
    output_dir = Path(__file__).resolve().parent / "data"

    # Pull ~1.5 to 2 years of daily data (covers ~250-500 trading days and recent quarters)
    end_date = datetime.today()
    start_date = end_date - timedelta(days=550)

    rf_df = fetch_risk_free_rate(start_date, end_date)
    all_companies_data = []

    for ticker in TARGET_COMPANIES:
        try:
            company_df = fetch_company_data(ticker, rf_df, start_date, end_date)
            all_companies_data.append(company_df)
        except Exception as e:
            print(f"Error processing {ticker}: {e}")

    # Combine all 10 companies into one master dataset and save to CSV
    master_df = pd.concat(all_companies_data, ignore_index=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "raw_credit_data.csv"
    master_df.to_csv(output_path, index=False)

    print("\n" + "=" * 60)
    print(f"SUCCESS! Saved {len(master_df):,} rows to {output_path}")
    print("=" * 60)
    print(master_df.head(10).to_string(index=False))


if __name__ == "__main__":
    main()