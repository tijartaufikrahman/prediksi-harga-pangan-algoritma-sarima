from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.tsa.stattools import acf, pacf
from math import sqrt
from sklearn.metrics import mean_absolute_error, mean_squared_error


from statsmodels.tsa.statespace.sarimax import SARIMAX
import warnings
warnings.filterwarnings("ignore")

from statsmodels.stats.diagnostic import acorr_ljungbox
from scipy.stats import jarque_bera


import numpy as np
import pandas as pd














app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ==========================
# REQUEST MODEL (SAMA)
# ==========================
class StationarityRequest(BaseModel):
    data: List[float]

# ==========================
# ADF TEST
# ==========================
@app.post("/adf-test")
def adf_test(req: StationarityRequest):

    y = np.array(req.data, dtype=float)

    if len(y) < 10:
        return {"error": "Data terlalu sedikit untuk ADF (min 10)"}

    adf_stat, p_value, _, _, crit_vals, _ = adfuller(
        y,
        autolag="AIC",
        regression="c"
    )

    is_stationary = p_value < 0.05

    return {
        "test": "ADF",
        "adf_statistic": float(adf_stat),
        "p_value": float(p_value),
        "critical_values": {k: float(v) for k, v in crit_vals.items()},
        "stationary": bool(is_stationary),
        "recommend_d": 0 if is_stationary else 1
    }

# ==========================
# KPSS TEST
# ==========================
@app.post("/kpss-test")
def kpss_test(req: StationarityRequest):

    y = np.array(req.data, dtype=float)

    if len(y) < 10:
        return {"error": "Data terlalu sedikit untuk KPSS (min 10)"}

    try:
        kpss_stat, p_value, lags, crit_vals = kpss(
            y,
            regression="c",   # level stationarity
            nlags="auto"
        )
    except Exception as e:
        return {"error": str(e)}

    # 🔥 KPSS KEBALIKAN ADF
    is_stationary = p_value >= 0.05

    return {
        "test": "KPSS",
        "kpss_statistic": float(kpss_stat),
        "p_value": float(p_value),
        "critical_values": {k: float(v) for k, v in crit_vals.items()},
        "stationary": bool(is_stationary),
        "recommend_d": 0 if is_stationary else 1,
        "note": "KPSS H0: data stasioner (kebalikan ADF)"
    }

# ==========================
# DIFFERENCING
# ==========================
@app.post("/difference")
def difference(req: StationarityRequest):

    y = np.array(req.data, dtype=float)

    if len(y) < 2:
        return {"error": "Data tidak cukup untuk differencing"}

    diff = np.diff(y)

    return {
        "d": 1,
        "data": diff.tolist()
    }




@app.post("/acf-plot")
def acf_plot(req: StationarityRequest):

    y = np.array(req.data, dtype=float)
    n = len(y)

    if n < 10:
        return {"error": "Data terlalu sedikit untuk ACF (min 10)"}

    nlags = 24

    # ACF + CI (statsmodels)
    acf_vals, confint = acf(
        y,
        nlags=nlags,
        fft=True,
        alpha=0.05
    )

    # === INI PENTING ===
    # plot_acf DI COLAB menggambar CI relatif terhadap 0
    # sedangkan confint adalah absolute
    ci_lower = confint[:, 0] - acf_vals
    ci_upper = confint[:, 1] - acf_vals

    return {
        "nlags": nlags,
        "acf": acf_vals.tolist(),
        "ci_lower": ci_lower.tolist(),
        "ci_upper": ci_upper.tolist(),
        "note": "CI per-lag + shading style (mirip plot_acf Colab)"
    }


@app.post("/pacf-plot")
def pacf_plot(req: StationarityRequest):

    y = np.array(req.data, dtype=float)
    n = len(y)

    if n < 10:
        return {"error": "Data terlalu sedikit untuk PACF (min 10)"}

    # jumlah lag (bulanan → 12)
    nlags = 24

    # hitung PACF
    pacf_vals = pacf(
        y,
        nlags=nlags,
        method="ywm"   # paling stabil & umum dipakai
    )

    # confidence interval (±1.96 / sqrt(N))
    conf = 1.96 / sqrt(n)

    return {
        "nlags": nlags,
        "pacf": pacf_vals.tolist(),  # lag 0 s/d nlags
        "confidence_interval": {
            "upper": conf,
            "lower": -conf
        },
        "note": "Spike PACF di luar CI menunjukkan indikasi AR (nilai p)"
    }











class SarimaEvalRequest(BaseModel):
    data: List[float]
    p_max: int
    d: int
    q_max: int
    P_max: int
    D: int
    Q_max: int
    s: int

# ==========================
# SARIMA EVALUATION (AIC & BIC)
# ==========================
@app.post("/sarima-evaluate")
def sarima_evaluate(req: SarimaEvalRequest):

    y = np.array(req.data, dtype=float)

    if len(y) < 10:
        return {"error": "Data terlalu sedikit untuk SARIMA (min 10)"}

    results = []

    for p in range(req.p_max + 1):
        for q in range(req.q_max + 1):
            for P in range(req.P_max + 1):
                for Q in range(req.Q_max + 1):

                    try:
                        model = SARIMAX(
                            y,
                            order=(p, req.d, q),
                            seasonal_order=(P, req.D, Q, req.s),
                            enforce_stationarity=False,
                            enforce_invertibility=False
                        )

                        fit = model.fit(disp=False)
                        residuals = fit.resid

                        # =========================
                        # LJUNG-BOX (WHITE NOISE)
                        # =========================
                        lb = acorr_ljungbox(
                            residuals,
                            lags=[req.s],
                            return_df=True
                        )

                        lb_p = float(lb["lb_pvalue"].iloc[0])
                        white_noise = lb_p > 0.05

                        # =========================
                        # JARQUE-BERA (NORMALITY)
                        # =========================
                        jb_stat, jb_p = jarque_bera(residuals)
                        normal = jb_p > 0.05

                        results.append({
                            "order": [p, req.d, q],
                            "seasonal_order": [P, req.D, Q, req.s],
                            "aic": round(float(fit.aic), 4),
                            "bic": round(float(fit.bic), 4),
                            "diagnostics": {
                                "ljung_box_pvalue": round(lb_p, 4),
                                "white_noise": bool(white_noise),
                                "jarque_bera_pvalue": round(float(jb_p), 4),
                                "normal": bool(normal)
                            }
                        })

                    except Exception:
                        continue

    # 🔥 SORT AIC TERKECIL DI API
    results.sort(key=lambda x: x["aic"])

    return {
        "models": results,
        "note": "Model diurutkan berdasarkan AIC terkecil. Diagnostic dilakukan pada setiap model."
    }




class SarimaDiagnosticRequest(BaseModel):
    data: List[float]
    order: List[int]            # [p,d,q]
    seasonal_order: List[int]   # [P,D,Q,s]

# ==========================
# SARIMA DIAGNOSTICS
# - White Noise (Ljung-Box)
# - Normality (Jarque-Bera)
# ==========================
@app.post("/sarima-diagnostics")
def sarima_diagnostics(req: SarimaDiagnosticRequest):

    y = np.array(req.data, dtype=float)

    if len(y) < 10:
        return {"error": "Data terlalu sedikit untuk diagnostics (min 10)"}

    try:
        model = SARIMAX(
            y,
            order=tuple(req.order),
            seasonal_order=tuple(req.seasonal_order),
            enforce_stationarity=False,
            enforce_invertibility=False
        )

        result = model.fit(disp=False)
        residuals = result.resid

        # =========================
        # 1️⃣ LJUNG-BOX
        # =========================
        lb = acorr_ljungbox(
            residuals,
            lags=[req.seasonal_order[3]],
            return_df=True
        )

        lb_stat = float(lb["lb_stat"].iloc[0])
        lb_pvalue = float(lb["lb_pvalue"].iloc[0])
        white_noise = lb_pvalue > 0.05

        # =========================
        # 2️⃣ JARQUE-BERA (FIX)
        # =========================
        jb_stat, jb_pvalue = jarque_bera(residuals)

        # skew & kurtosis manual
        std_res = (residuals - residuals.mean()) / residuals.std()
        skew = float(np.mean(std_res**3))
        kurt = float(np.mean(std_res**4))

        normal = jb_pvalue > 0.05

        return {
            "white_noise_test": {
                "method": "Ljung-Box",
                "lag": req.seasonal_order[3],
                "statistic": round(lb_stat, 4),
                "p_value": round(lb_pvalue, 4),
                "white_noise": bool(white_noise)
            },
            "normality_test": {
                "method": "Jarque-Bera",
                "statistic": round(float(jb_stat), 4),
                "p_value": round(float(jb_pvalue), 4),
                "normal": bool(normal),
                "skewness": round(skew, 4),
                "kurtosis": round(kurt, 4)
            },
            "residuals": residuals.tolist(),
            "conclusion": {
                "model_adequate": bool(white_noise and normal)
            }
        }

    except Exception as e:
        return {"error": str(e)}


# ===============================
# class SarimaRequest(BaseModel):
#     train: List[float]
#     actual: List[float]

# # =========================
# # ENDPOINT
# # =========================
# @app.post("/sarima/grid-search")
# def sarima_grid_search(req: SarimaRequest):

#     y = np.array(req.train, dtype=float)
#     actual_future = np.array(req.actual, dtype=float)
#     n_forecast = len(actual_future)

#     # PARAMETER
#     p_vals = range(0, 3)
#     d_vals = range(0, 3)   # d = 0,1,2
#     q_vals = range(0, 3)

#     # P_vals = range(0, 3)
#     # D_vals = range(0, 3)   # d = 0,1,2
#     # Q_vals = range(0, 3)
#     P_vals = range(0, 3)
#     D_vals = range(0, 3)   # d = 0,1,2
#     Q_vals = range(0, 3)

#     # s = 12
#     # s = 12
#     # s = 12
#     # s = 12
#     # s = 10
#     s = 11
#     # s = 4
#     # s = 3
    
#     second = 0
#     results = []

#     for p in p_vals:
#         for d in d_vals:
#             for q in q_vals:
#                 for P in P_vals:
#                     for D in D_vals:
#                         for Q in Q_vals:
                            
#                             second += 1
#                             print(second)

#                             try:
#                                 model = SARIMAX(
#                                     y,
#                                     order=(p, d, q),
#                                     seasonal_order=(P, D, Q, s),
#                                     enforce_stationarity=False,
#                                     enforce_invertibility=False
#                                 )

#                                 fit = model.fit(disp=False)

#                                 forecast = fit.get_forecast(
#                                     steps=n_forecast
#                                 ).predicted_mean

#                                 mae = mean_absolute_error(actual_future, forecast)
#                                 rmse = np.sqrt(mean_squared_error(actual_future, forecast))
#                                 mape = np.mean(
#                                     np.abs((actual_future - forecast) / actual_future)
#                                 ) * 100

#                                 resid = fit.resid
#                                 resid = resid[~np.isnan(resid)]

#                                 lb = acorr_ljungbox(
#                                     resid,
#                                     lags=[s],
#                                     return_df=True
#                                 )

#                                 white_noise = lb["lb_pvalue"].iloc[0] > 0.05

#                                 # if white_noise:
#                                 results.append({
#                                     "order": [p, d, q],
#                                     "seasonal": [P, D, Q, s],
#                                     "MAPE": round(mape, 2),
#                                     "RMSE": round(rmse, 2),
#                                     "AIC": round(fit.aic, 2),
#                                     "forecast": forecast.tolist(),
#                                     "white_noise" : lb["lb_pvalue"].iloc[0]
#                                 })
#                             except Exception:
#                                 continue

#     if not results:
#         return {
#             "success": False,
#             "message": "Tidak ada model yang lolos uji white noise"
#         }

#     df = pd.DataFrame(results)
#     df = df.sort_values(["MAPE", "RMSE", "AIC"])
#     # df = df.sort_values(["AIC", "MAPE", "RMSE"])

#     print("/sarima/grid-search : Success")
#     return {
#         "success": True,
#         "total_model": len(df),
#         "models": df.to_dict(orient="records")
#     }


from pydantic import BaseModel
from typing import List

class SarimaRequest(BaseModel):
    train: List[float]
    actual: List[float]

    # 🔥 PARAMETER GRID (MAX)
    max_p: int = 2
    max_d: int = 1
    max_q: int = 2

    max_P: int = 1
    max_D: int = 1
    max_Q: int = 1

    s: int = 12
@app.post("/sarima/grid-search")
def sarima_grid_search(req: SarimaRequest):

    y = np.array(req.train, dtype=float)
    actual_future = np.array(req.actual, dtype=float)
    n_forecast = len(actual_future)

    # ================= GRID PARAMETER DARI REQUEST =================
    p_vals = range(0, req.max_p + 1)
    d_vals = range(0, req.max_d + 1)
    q_vals = range(0, req.max_q + 1)

    P_vals = range(0, req.max_P + 1)
    D_vals = range(0, req.max_D + 1)
    Q_vals = range(0, req.max_Q + 1)

    s = req.s

    results = []
    counter = 0

    for p in p_vals:
        for d in d_vals:
            for q in q_vals:
                for P in P_vals:
                    for D in D_vals:
                        for Q in Q_vals:

                            counter += 1
                            print("Try model:", counter, (p, d, q), (P, D, Q, s))

                            try:
                                model = SARIMAX(
                                    y,
                                    order=(p, d, q),
                                    seasonal_order=(P, D, Q, s),
                                    enforce_stationarity=False,
                                    enforce_invertibility=False
                                )

                                fit = model.fit(disp=False)

                                forecast = fit.get_forecast(
                                    steps=n_forecast
                                ).predicted_mean

                                rmse = np.sqrt(mean_squared_error(actual_future, forecast))
                                mape = np.mean(
                                    np.abs((actual_future - forecast) / actual_future)
                                ) * 100

                                resid = fit.resid
                                resid = resid[~np.isnan(resid)]

                                lb = acorr_ljungbox(
                                    resid,
                                    lags=[s],
                                    return_df=True
                                )

                                results.append({
                                    "order": [p, d, q],
                                    "seasonal": [P, D, Q, s],
                                    "MAPE": round(float(mape), 2),
                                    "RMSE": round(float(rmse), 2),
                                    "AIC": round(float(fit.aic), 2),
                                    "forecast": forecast.tolist(),
                                    "white_noise": float(lb["lb_pvalue"].iloc[0])
                                })

                            except Exception as e:
                                # 🔥 debug aman
                                print("Skip:", e)
                                continue

    if not results:
        return {
            "success": False,
            "message": "Tidak ada model yang berhasil dievaluasi"
        }

    df = pd.DataFrame(results)
    df = df.sort_values(["MAPE", "RMSE", "AIC"])

    return {
        "success": True,
        "total_model": len(df),
        "models": df.to_dict(orient="records")
    }




# ===============================


# ==================


class ForecastRequest(BaseModel):
    series: List[float]   # 🔥 dari GLOBAL_AGGREGATED_DATA.map(avg)

    p: int
    d: int
    q: int

    P: int
    D: int
    Q: int
    s: int

    n_forecast: int


@app.post("/forecast/sarima")
def sarima_forecast(req: ForecastRequest):

    y = np.array(req.series, dtype=float)

    model = SARIMAX(
        y,
        order=(req.p, req.d, req.q),
        seasonal_order=(req.P, req.D, req.Q, req.s),
        enforce_stationarity=False,
        enforce_invertibility=False
    )

    fit = model.fit(disp=False)

    forecast = fit.get_forecast(steps=req.n_forecast).predicted_mean

    resid = fit.resid
    resid = resid[~np.isnan(resid)]

    lb = acorr_ljungbox(resid, lags=[req.s], return_df=True)
    jb_stat, jb_pvalue = jarque_bera(resid)

    return {
        "success": True,
        "model": {
            "order": [req.p, req.d, req.q],
            "seasonal": [req.P, req.D, req.Q, req.s],
            "AIC": float(fit.aic)
        },
        "diagnostic": {
            "white_noise": bool(lb["lb_pvalue"].iloc[0] > 0.05),
            "ljung_box_pvalue": float(lb["lb_pvalue"].iloc[0]),
            "normal_residual": bool(jb_pvalue > 0.05),
            "jarque_bera_pvalue": float(jb_pvalue)
        },
        "forecast": forecast.tolist(),
        "residual": resid.tolist()
    }

# ==================

# ==========================
# ROOT
# ==========================
@app.get("/")
def root():
    return {
        "status": "API is running",
        "endpoints": [
            "/adf-test",
            "/kpss-test"
        ]
    }
