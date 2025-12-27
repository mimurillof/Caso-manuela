import pandas as pd
import numpy as np
import scipy.optimize as sco
from datetime import datetime

# File Paths
file_stocks = 'c:\\Users\\mikia\\Downloads\\Caso manuela\\9wCWeb1vSFaAlnm9b6hWKw_367760066e684b0fb5716ecbb9e58bf1_Datos-Caso-Final.xlsx'
file_yields = 'c:\\Users\\mikia\\Downloads\\Caso manuela\\par-yield-curve-rates-2020-2022.csv'

print("--- 1. LOADING DATA ---")
# 1. Load Data
# Load Betas from the header section (Row 1, 0-indexed)
df_meta = pd.read_excel(file_stocks, header=None, nrows=5)
betas = {
    'APPL': float(df_meta.iloc[2, 7]),
    'MSFT': float(df_meta.iloc[2, 8]),
    'AMZN': float(df_meta.iloc[2, 9]),
    'S&P500': 1.0 # Market beta
}
print("Betas:", betas)

# Load Market Data
df_stocks = pd.read_excel(file_stocks, header=0)
# Clean stocks dataframe - The actual data starts properly but we need to ensure correct types
# Based on inspection, columns are Date, APPL, MSFT, AMZN, S&P500.
# Drop extra columns
df_stocks = df_stocks[['Date', 'APPL', 'MSFT', 'AMZN', 'S&P500']]
df_stocks['Date'] = pd.to_datetime(df_stocks['Date'])
df_stocks.set_index('Date', inplace=True)
df_stocks.sort_index(inplace=True) # Ensure chronological order
print("Stock Data Range:", df_stocks.index.min(), "to", df_stocks.index.max())

# Load Yield Data
df_yields = pd.read_csv(file_yields)
df_yields['Date'] = pd.to_datetime(df_yields['Date'])
df_yields.set_index('Date', inplace=True)
# Isolate September Data (2020, 2021, 2022)
sept_mask = (df_yields.index.month == 9) & (df_yields.index.year.isin([2020, 2021, 2022]))
df_yield_sept = df_yields[sept_mask].copy()
print("Isolated September Yields (Rows):", len(df_yield_sept))

print("\n--- 2. CALCULATING RETURNS ---")
# 2. Returns and Stats
# Daily Arithmetic Returns: R_t = P_t / P_{t-1} - 1
returns = df_stocks.pct_change().dropna()
# Expected Annual Return (Mean * 252)
exp_annual_return = returns.mean() * 252
# Annual Volatility (Std * sqrt(252))
annual_volatility = returns.std() * np.sqrt(252)

print("Expected Annual Returns:\n", exp_annual_return)
print("Annual Volatility:\n", annual_volatility)

print("\n--- 3. PORTFOLIO OPTIMIZATION ---")
# 3. Optimization (Min Variance for Stocks: APPL, MSFT, AMZN)
stocks_subset = ['APPL', 'MSFT', 'AMZN']
cov_matrix = returns[stocks_subset].cov() * 252

def portfolio_volatility(weights, cov_matrix):
    return np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))

num_assets = len(stocks_subset)
args = (cov_matrix,)
constraints = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1})
bounds = tuple((0, 1) for asset in range(num_assets))
init_guess = num_assets * [1. / num_assets,]

opt_result = sco.minimize(portfolio_volatility, init_guess, args=args, method='SLSQP', bounds=bounds, constraints=constraints)

opt_weights = opt_result.x
opt_vol = opt_result.fun
opt_ret = np.sum(returns[stocks_subset].mean() * opt_weights) * 252

print("Optimal Weights (APPL, MSFT, AMZN):", opt_weights)
print("Min Var Portfolio Volatility:", opt_vol)
print("Min Var Portfolio Return:", opt_ret)

print("\n--- 4. CAPM & STRATEGY ---")
# 4. CAPM
# Risk Free Rate: target date 2021-09-01, 10 Yr yield
# Note: Format in CSV might be 1.50 for 1.50%, need to check. Assuming percent based on 1.xx values.
try:
    rf_date = pd.Timestamp('2021-09-01')
    # If exact date missing, use nearest or handle error. CSV usually has market days.
    # 2021-09-01 was a Wednesday, should exist.
    rf_value_raw = df_yields.loc[rf_date, '10 Yr']
    rf = rf_value_raw / 100.0 # Convert 1.28 -> 0.0128
except KeyError:
    print("Exact date 2021-09-01 not found in yields, using closest")
    idx = df_yields.index.get_indexer([pd.Timestamp('2021-09-01')], method='nearest')[0]
    rf_value_raw = df_yields.iloc[idx]['10 Yr']
    rf = rf_value_raw / 100.0

print(f"Risk Free Rate (Rf) used: {rf:.4f} ({rf_value_raw}%)")

rm_annual = exp_annual_return['S&P500']
print(f"Market Return (Rm): {rm_annual:.4f}")

# CAPM Expected Returns
capm_returns = {}
for stock in stocks_subset:
    beta = betas[stock]
    capm_ret = rf + beta * (rm_annual - rf)
    capm_returns[stock] = capm_ret
    print(f"CAPM Return {stock}: {capm_ret:.4f}")

# Strategy: 50% Market (S&P500), 50% Risk Free
# Using S&P500 data for Market stats
sigma_m = annual_volatility['S&P500']
sharpe_m = (rm_annual - rf) / sigma_m
print(f"Market Sharpe Ratio: {sharpe_m:.4f}")

# Portfolio Final
w_m = 0.5
w_rf = 0.5
port_final_ret = w_m * rm_annual + w_rf * rf
port_final_vol = w_m * sigma_m # Vol of Rf is 0 and correlation is 0
print(f"Final Strategy Return: {port_final_ret:.4f}")
print(f"Final Strategy Volatility: {port_final_vol:.4f}")

# Projection
initial_capital = 2000000
years = 10
future_value = initial_capital * ((1 + port_final_ret) ** years)
print(f"Projected Value in {years} years: ${future_value:,.2f}")

print("\n--- VERIFICATION COMPLETE ---")
