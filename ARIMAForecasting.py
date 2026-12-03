#ARIMA forecasting with diagnostics
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.stats.diagnostic import acorr_ljungbox
m = SARIMAX(train["load"], exog=train[["temp"]],
order=(2, 1, 1), seasonal_order=(1, 0, 1, 24)).fit(disp=False)
print(m.aic) # compare candidate orders
fc = m.get_forecast(steps=24, exog=test[["temp"]][:24])
mean, ci = fc.predicted_mean, fc.conf_int(alpha=0.2) print(acorr_ljungbox(m.resid, lags=[24])) # 80% interval
# residuals should be white
