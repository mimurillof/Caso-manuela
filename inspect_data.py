import pandas as pd
try:
    df = pd.read_excel('c:\\Users\\mikia\\Downloads\\Caso manuela\\9wCWeb1vSFaAlnm9b6hWKw_367760066e684b0fb5716ecbb9e58bf1_Datos-Caso-Final.xlsx')
    print("COLUMNS:", df.columns.tolist())
    print("HEAD:")
    print(df.head())
    print("TAIL:")
    print(df.tail())
except Exception as e:
    print(f"Error: {e}")
