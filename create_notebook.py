import json

# Define the notebook structure
notebook = {
    "cells": [],
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "codemirror_mode": {
                "name": "ipython",
                "version": 3
            },
            "file_extension": ".py",
            "mimetype": "text/x-python",
            "name": "python",
            "nbconvert_exporter": "python",
            "pygments_lexer": "ipython3",
            "version": "3.8.5"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 4
}

# Helper to add cells
def add_markdown(content):
    notebook["cells"].append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in content.split("\n")]
    })

def add_code(content):
    notebook["cells"].append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in content.split("\n")]
    })

# --- NOTEBOOK CONTENT ---

# Cell 1: Title
add_markdown("""# Solución Caso: Las nuevas responsabilidades de Manuela
Análisis de inversión en el mercado de capitales.

Este notebook resuelve el caso planteado, analizando datos históricos de acciones (Apple, Microsoft, Amazon, S&P500) y de bonos del tesoro (Yields) para definir una estrategia de inversión óptima para el patrimonio familiar de Manuela.""")

# Cell 2: Imports
add_code("""import pandas as pd
import numpy as np
import scipy.optimize as sco
import matplotlib.pyplot as plt

%matplotlib inline""")

# Cell 3: Data Loading
add_code("""# Rutas de Archivos (Ajustar si es necesario)
file_stocks = '9wCWeb1vSFaAlnm9b6hWKw_367760066e684b0fb5716ecbb9e58bf1_Datos-Caso-Final.xlsx'
file_yields = 'par-yield-curve-rates-2020-2022.csv'

# 1. Cargar Datos de Acciones y Betas
# Los Betas están en la fila 2 del Excel (índice 1 de datos, si header=0 es la fila 0)
# Para consistencia leemos el header específico para Betas
df_meta = pd.read_excel(file_stocks, header=None, nrows=5)

# Extracción de Betas (Fila con índice 2 en df_meta correspondientes al archivo original fila 3)
betas = {
    'APPL': float(df_meta.iloc[2, 7]),
    'MSFT': float(df_meta.iloc[2, 8]),
    'AMZN': float(df_meta.iloc[2, 9]),
    'S&P500': 1.0
}
print("Betas extraídos:", betas)

# Cargar Histórico de Precios
df_stocks = pd.read_excel(file_stocks, header=0)
df_stocks = df_stocks[['Date', 'APPL', 'MSFT', 'AMZN', 'S&P500']]
df_stocks['Date'] = pd.to_datetime(df_stocks['Date'])
df_stocks.set_index('Date', inplace=True)
df_stocks.sort_index(inplace=True)

print("Rango de Fechas Acciones:", df_stocks.index.min(), "a", df_stocks.index.max())
df_stocks.head()""")

# Cell 4: Yield Data
add_code("""# 2. Cargar Datos de Bonos (Yields) y Aislar Septiembre 2020-2022
df_yields = pd.read_csv(file_yields)
df_yields['Date'] = pd.to_datetime(df_yields['Date'])
df_yields.set_index('Date', inplace=True)

# Filiprar datos de Septiembre para los años 2020, 2021, 2022
sept_mask = (df_yields.index.month == 9) & (df_yields.index.year.isin([2020, 2021, 2022]))
df_yield_sept = df_yields[sept_mask].copy()

print("Datos de Yields en Septiembre (2020-2022):")
df_yield_sept[['1 Mo', '1 Yr', '10 Yr']].head()""")

# Cell 5: Returns & Volatility
add_markdown("""## 1. Análisis Descriptivo: Retornos y Volatilidad
Calculamos los retornos aritméticos diarios, y anualizamos el retorno esperado y la volatilidad.""")

add_code("""# Retornos Diarios
returns = df_stocks.pct_change().dropna()

# Anualización (252 días de trading)
exp_annual_return = returns.mean() * 252
annual_volatility = returns.std() * np.sqrt(252)

print("Retornos Esperados Anuales:\\n", exp_annual_return)
print("\\nVolatilidad Anual:\\n", annual_volatility)

# Gráfico Riesgo vs Retorno
plt.figure(figsize=(10, 6))
plt.scatter(annual_volatility, exp_annual_return, marker='o', s=100)
for i, txt in enumerate(exp_annual_return.index):
    plt.annotate(txt, (annual_volatility[i], exp_annual_return[i]), xytext=(10,10), textcoords='offset points')
plt.title('Riesgo vs Retorno (Acciones Individuales)')
plt.xlabel('Volatilidad Anual (Riesgo)')
plt.ylabel('Retorno Esperado Anual')
plt.grid(True)
plt.show()""")

# Cell 6: Markowitz Optimization
add_markdown("""## 2. Optimización de Portafolio (Markowitz)
Buscamos el portafolio de **Mínima Varianza** compuesto por las 3 acciones: Apple, Microsoft y Amazon.""")

add_code("""stocks_subset = ['APPL', 'MSFT', 'AMZN']
cov_matrix = returns[stocks_subset].cov() * 252

def portfolio_volatility(weights, cov_matrix):
    return np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))

num_assets = len(stocks_subset)
args = (cov_matrix,)
constraints = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1})
bounds = tuple((0, 1) for asset in range(num_assets))
init_guess = num_assets * [1. / num_assets,]

# Optimización
opt_result = sco.minimize(portfolio_volatility, init_guess, args=args, method='SLSQP', bounds=bounds, constraints=constraints)

opt_weights = opt_result.x
opt_vol = opt_result.fun
opt_ret = np.sum(returns[stocks_subset].mean() * opt_weights) * 252

print("Pesos Óptimos (Min Varianza):")
for s, w in zip(stocks_subset, opt_weights):
    print(f"{s}: {w:.4f}")

print(f"Volatilidad Portafolio: {opt_vol:.4f}")
print(f"Retorno Portafolio: {opt_ret:.4f}")""")

# Cell 7: CAPM
add_markdown("""## 3. Modelo CAPM
Calculamos el retorno esperado usando el Capital Asset Pricing Model.
* **Tasa Libre de Riesgo (Rf)**: Yield del bono a 10 años al 1 de Septiembre de 2021.
* **Retorno de Mercado (Rm)**: Retorno anualizado del S&P500.""")

add_code("""# Obtener Tasa Libre de Riesgo (1 de Sept 2021)
try:
    rf_date = pd.Timestamp('2021-09-01')
    rf_val = df_yields.loc[rf_date, '10 Yr']
    rf = rf_val / 100.0
except KeyError:
    # Buscar fecha más cercana si no existe exacta
    idx = df_yields.index.get_indexer([pd.Timestamp('2021-09-01')], method='nearest')[0]
    rf_val = df_yields.iloc[idx]['10 Yr']
    rf = rf_val / 100.0

print(f"Risk Free Rate (Rf) al 1 Sept 2021: {rf:.4f} ({rf_val}%)")

rm_annual = exp_annual_return['S&P500']
print(f"Market Return (Rm - S&P500): {rm_annual:.4f}")

# Cálculo CAPM
print("\\nRetornos Esperados (CAPM):")
capm_returns = {}
betas_list = []
capm_vals = []

for stock in stocks_subset + ['S&P500']:
    beta = betas[stock]
    capm_ret = rf + beta * (rm_annual - rf)
    capm_returns[stock] = capm_ret
    betas_list.append(beta)
    capm_vals.append(capm_ret)
    print(f"{stock} (Beta {beta}): {capm_ret:.4f}")

# Gráfico SML
plt.figure(figsize=(10, 6))
plt.plot([0, 2], [rf, rf + 2*(rm_annual-rf)], 'r--', label='SML')
plt.scatter(betas_list, capm_vals, c='blue', s=100)
for i, txt in enumerate(stocks_subset + ['S&P500']):
    plt.annotate(txt, (betas_list[i], capm_vals[i]), xytext=(5,-10), textcoords='offset points')
plt.xlabel('Beta')
plt.ylabel('Retorno Esperado')
plt.title('Security Market Line (SML)')
plt.legend()
plt.grid(True)
plt.show()""")

# Cell 8: Strategy & Projection
add_markdown("""## 4. Estrategia Final y Proyección
Manuela decide invertir el **50% en el Mercado (S&P500)** y el **50% en el Activo Libre de Riesgo (Bonos 10 Años)**.

Calculamos el retorno y riesgo de este portafolio mixto y proyectamos el patrimonio a 10 años.""")

add_code("""# Estrategia 50/50
w_market = 0.50
w_rf = 0.50

# Sharpe Ratio del Mercado
sigma_m = annual_volatility['S&P500']
sharpe_m = (rm_annual - rf) / sigma_m
print(f"Sharpe Ratio Mercado: {sharpe_m:.4f}")

# Retorno y Volatilidad del Portafolio Final
port_final_ret = w_market * rm_annual + w_rf * rf
port_final_vol = w_market * sigma_m # La volatilidad del activo libre de riesgo es 0

print(f"\\n--- Resultados Estrategia Manuela ---")
print(f"Retorno Esperado Portafolio: {port_final_ret:.4f} ({port_final_ret*100:.2f}%)")
print(f"Volatilidad Portafolio: {port_final_vol:.4f} ({port_final_vol*100:.2f}%)")

# Proyección a 10 años
initial_capital = 2_000_000
years = 10
future_value = initial_capital * ((1 + port_final_ret) ** years)

print(f"\\n--- Proyección de Patrimonio ---")
print(f"Capital Inicial: ${initial_capital:,.2f}")
print(f"Valor Futuro en {years} años: ${future_value:,.2f}")""")

# Write file
with open('Solucion_Caso_Manuela.ipynb', 'w', encoding='utf-8') as f:
    json.dump(notebook, f, indent=1)

print("Notebook created successfully: Solucion_Caso_Manuela.ipynb")
