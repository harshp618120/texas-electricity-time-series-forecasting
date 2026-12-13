import pandas as pd
import numpy as np
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.stattools import acf

df = pd.read_excel("../data/data_quality_and_transformation.xlsx", sheet_name="Data")
df.columns = df.columns.str.strip()
df["Date"] = pd.to_datetime(df["Date"])
df.set_index("Date", inplace=True)

train = df[df["Set"] == "Train"]["Generation_MWh"]

# MODEL 1
print("MODEL 1: SARIMA(0,0,1)(0,1,1)[12]")

model = SARIMAX(train, order=(0,0,1), seasonal_order=(0,1,1,12))
results = model.fit(disp=False)

print("AIC:", results.aic)
print("BIC:", results.bic)

print("\nPredicted Values:")
print(results.fittedvalues)

residuals = results.resid[12:]

print("\nResidual Summary:")
print("Mean:", residuals.mean())
print("Std Dev:", residuals.std())
print("Min:", residuals.min())
print("Max:", residuals.max())
print("Variance:", residuals.var())

lb = acorr_ljungbox(residuals, lags=40, return_df=True)

print("\nLjung-Box Test Results")
for i in range(1,41):
    p = lb.loc[i,"lb_pvalue"]
    if p > 0.05:
        print("Lag", i, "p-value =", p, "PASS")
    else:
        print("Lag", i, "p-value =", p, "FAIL")

acf_values = acf(residuals, nlags=40)
band = 1.96 / np.sqrt(len(residuals))

print("\nConfidence band =", band)
print("\nACF Values")
for i in range(1,41):
    if abs(acf_values[i]) > band:
        print("Lag", i, "ACF =", acf_values[i], "FAIL ***")
    else:
        print("Lag", i, "ACF =", acf_values[i], "PASS")


# MODEL 2
print("\nMODEL 2: SARIMA(1,0,0)(0,1,1)[12]")

model = SARIMAX(train, order=(1,0,0), seasonal_order=(0,1,1,12))
results = model.fit(disp=False)

print("AIC:", results.aic)
print("BIC:", results.bic)

print("\nPredicted Values:")
print(results.fittedvalues)

residuals = results.resid[12:]

print("\nResidual Summary:")
print("Mean:", residuals.mean())
print("Std Dev:", residuals.std())
print("Min:", residuals.min())
print("Max:", residuals.max())
print("Variance:", residuals.var())

lb = acorr_ljungbox(residuals, lags=40, return_df=True)

print("\nLjung-Box Test Results")
for i in range(1,41):
    p = lb.loc[i,"lb_pvalue"]
    if p > 0.05:
        print("Lag", i, "p-value =", p, "PASS")
    else:
        print("Lag", i, "p-value =", p, "FAIL")

acf_values = acf(residuals, nlags=40)

print("\nConfidence band =", band)
print("\nACF Values")
for i in range(1,41):
    if abs(acf_values[i]) > band:
        print("Lag", i, "ACF =", acf_values[i], "FAIL ***")
    else:
        print("Lag", i, "ACF =", acf_values[i], "PASS")


# MODEL 3
print("\nMODEL 3: SARIMA(1,0,1)(0,1,1)[12]")

model = SARIMAX(train, order=(1,0,1), seasonal_order=(0,1,1,12))
results = model.fit(disp=False)

print("AIC:", results.aic)
print("BIC:", results.bic)

print("\nPredicted Values:")
print(results.fittedvalues)

residuals = results.resid[12:]

print("\nResidual Summary:")
print("Mean:", residuals.mean())
print("Std Dev:", residuals.std())
print("Min:", residuals.min())
print("Max:", residuals.max())
print("Variance:", residuals.var())

lb = acorr_ljungbox(residuals, lags=40, return_df=True)

print("\nLjung-Box Test Results")
for i in range(1,41):
    p = lb.loc[i,"lb_pvalue"]
    if p > 0.05:
        print("Lag", i, "p-value =", p, "PASS")
    else:
        print("Lag", i, "p-value =", p, "FAIL")

acf_values = acf(residuals, nlags=40)

print("\nConfidence band =", band)
print("\nACF Values")
for i in range(1,41):
    if abs(acf_values[i]) > band:
        print("Lag", i, "ACF =", acf_values[i], "FAIL ***")
    else:
        print("Lag", i, "ACF =", acf_values[i], "PASS")


# MODEL 4
print("\nMODEL 4: SARIMA(0,0,1)(1,1,1)[12]")

model = SARIMAX(train, order=(0,0,1), seasonal_order=(1,1,1,12))
results = model.fit(disp=False)

print("AIC:", results.aic)
print("BIC:", results.bic)

print("\nPredicted Values:")
print(results.fittedvalues)

residuals = results.resid[12:]

print("\nResidual Summary:")
print("Mean:", residuals.mean())
print("Std Dev:", residuals.std())
print("Min:", residuals.min())
print("Max:", residuals.max())
print("Variance:", residuals.var())

lb = acorr_ljungbox(residuals, lags=40, return_df=True)

print("\nLjung-Box Test Results")
for i in range(1,41):
    p = lb.loc[i,"lb_pvalue"]
    if p > 0.05:
        print("Lag", i, "p-value =", p, "PASS")
    else:
        print("Lag", i, "p-value =", p, "FAIL")

acf_values = acf(residuals, nlags=40)

print("\nConfidence band =", band)
print("\nACF Values")
for i in range(1,41):
    if abs(acf_values[i]) > band:
        print("Lag", i, "ACF =", acf_values[i], "FAIL ***")
    else:
        print("Lag", i, "ACF =", acf_values[i], "PASS")