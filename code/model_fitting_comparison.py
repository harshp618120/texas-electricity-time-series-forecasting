import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

df = pd.read_excel("../data/data_quality_and_transformation.xlsx", sheet_name="Data")

df.columns = df.columns.str.strip()

print("Columns found:", df.columns)

df["Date"] = pd.to_datetime(df["Date"])

df.set_index("Date", inplace=True) 

train = df[df["Set"] == "Train"]["Generation_MWh"] 

# Model 1
model1 = SARIMAX(train, order=(0,0,1), seasonal_order=(0,1,1,12))
results1 = model1.fit(disp=False)
print("Model 1 AIC:", results1.aic)
print("Model 1 BIC:", results1.bic)

# Model 2
model2 = SARIMAX(train, order=(1,0,0), seasonal_order=(0,1,1,12))
results2 = model2.fit(disp=False)
print("Model 2 AIC:", results2.aic)
print("Model 2 BIC:", results2.bic)

# Model 3
model3 = SARIMAX(train, order=(1,0,1), seasonal_order=(0,1,1,12))
results3 = model3.fit(disp=False)
print("Model 3 AIC:", results3.aic)
print("Model 3 BIC:", results3.bic)

# Model 4
model4 = SARIMAX(train, order=(0,0,1), seasonal_order=(1,1,1,12))
results4 = model4.fit(disp=False)
print("Model 4 AIC:", results4.aic)
print("Model 4 BIC:", results4.bic)



