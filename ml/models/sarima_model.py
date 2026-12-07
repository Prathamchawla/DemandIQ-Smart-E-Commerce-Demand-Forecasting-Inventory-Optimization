"""Per-SKU SARIMA statistical time-series forecaster using statsmodels."""

from __future__ import annotations

import logging
import warnings
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

logger = logging.getLogger(__name__)


class PerSkuSarimaForecaster:
    """Fits seasonal ARIMA(p,d,q)(P,D,Q,s=7) independently per SKU.

    Why SARIMA alongside GBDTs?
    - Captures explicit autoregressive (AR), differencing (I), moving-average (MA),
      and 7-day weekly seasonal structure per SKU without cross-product pooling.
    - Serves as a classical statistical benchmark demonstrating where global ML models
      (XGBoost/LightGBM) outperform single-series models on intermittent/promo-driven SKUs.
    """

    name = "sarima"

    def __init__(
        self,
        order: Tuple[int, int, int] = (1, 0, 1),
        seasonal_order: Tuple[int, int, int, int] = (1, 0, 1, 7),
        max_skus: int = 60,
    ):
        self.order = order
        self.seasonal_order = seasonal_order
        self.max_skus = max_skus
        self.fitted_results: Dict[str, object] = {}
        self.fallback_means: Dict[str, float] = {}
        self.last_train_dates: Dict[str, pd.Timestamp] = {}

    def fit(self, train_df: pd.DataFrame) -> "PerSkuSarimaForecaster":
        """Fit a SARIMA model for each SKU's chronological daily series."""
        df = train_df.sort_values(["stock_code", "sales_date"])
        skus = sorted(df["stock_code"].unique())[: self.max_skus]

        for sku in skus:
            sub = df[df["stock_code"] == sku]
            series = sub["quantity_sold"].astype(float).to_numpy()
            self.fallback_means[sku] = float(np.mean(series)) if len(series) > 0 else 0.0
            self.last_train_dates[sku] = pd.Timestamp(sub["sales_date"].max())

            if len(series) < 35 or np.std(series) < 1e-6:
                continue

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    model = SARIMAX(
                        series,
                        order=self.order,
                        seasonal_order=self.seasonal_order,
                        enforce_stationarity=False,
                        enforce_invertibility=False,
                    )
                    res = model.fit(disp=False, maxiter=50)
                    self.fitted_results[sku] = res
                except Exception as exc:
                    logger.debug("SARIMA fallback to mean for %s: %s", sku, exc)
        logger.info("Fitted SARIMA models for %d / %d SKUs.", len(self.fitted_results), len(skus))
        return self

    def predict(self, eval_df: pd.DataFrame) -> np.ndarray:
        """Forecast out-of-sample steps for every row in eval_df."""
        preds = np.zeros(len(eval_df), dtype=float)
        sku_forecasts: Dict[str, np.ndarray] = {}

        for sku, grp in eval_df.groupby("stock_code"):
            max_step = int((pd.to_datetime(grp["sales_date"]).max() - self.last_train_dates.get(sku, pd.to_datetime(grp["sales_date"]).min())).days)
            steps = max(max_step, len(grp), 1)
            if sku in self.fitted_results:
                try:
                    fc = np.asarray(self.fitted_results[sku].forecast(steps=steps), dtype=float)
                    sku_forecasts[sku] = np.clip(fc, 0.0, None)
                except Exception:
                    sku_forecasts[sku] = np.full(steps, self.fallback_means.get(sku, 0.0))
            else:
                sku_forecasts[sku] = np.full(steps, self.fallback_means.get(sku, 0.0))

        for idx, row in eval_df.reset_index(drop=True).iterrows():
            sku = row["stock_code"]
            last_dt = self.last_train_dates.get(sku)
            fc_arr = sku_forecasts.get(sku)
            if last_dt is not None and fc_arr is not None:
                step_idx = max(0, int((pd.Timestamp(row["sales_date"]) - last_dt).days) - 1)
                step_idx = min(step_idx, len(fc_arr) - 1)
                preds[idx] = fc_arr[step_idx]
            else:
                preds[idx] = self.fallback_means.get(sku, 0.0)

        return np.clip(preds, 0.0, None)
