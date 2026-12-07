"""Tabular ML forecasting models, Seasonal Naive baseline, and validation-weighted ensemble."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from scipy.optimize import minimize
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from xgboost import XGBRegressor

from ml.features.engineering import CATEGORICAL_FEATURE_COLUMNS, NUMERIC_FEATURE_COLUMNS

logger = logging.getLogger(__name__)


class SeasonalNaiveBaseline:
    """Baseline forecaster: predicts day t demand as sales_lag_7 (same weekday last week)."""

    name = "seasonal_naive"

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "SeasonalNaiveBaseline":
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        lag7 = X["sales_lag_7"].fillna(X["rolling_mean_7"]).fillna(0.0).to_numpy(dtype=float)
        return np.clip(lag7, 0.0, None)


def _build_linear_pipeline(alpha: float = 5.0) -> Pipeline:
    """Build Ridge-regularized Linear Regression with StandardScaler + OneHotEncoder."""
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]),
                NUMERIC_FEATURE_COLUMNS,
            ),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURE_COLUMNS,
            ),
        ],
        remainder="drop",
    )
    return Pipeline(steps=[("preprocessor", preprocessor), ("regressor", Ridge(alpha=alpha))])


def _build_tree_preprocessor() -> ColumnTransformer:
    """Ordinal encoding + median imputation for tree-based models (RF, XGBoost, LightGBM)."""
    return ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), NUMERIC_FEATURE_COLUMNS),
            (
                "cat",
                OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                CATEGORICAL_FEATURE_COLUMNS,
            ),
        ],
        remainder="drop",
    )


class TabularForecaster:
    """Unified wrapper around sklearn/XGBoost/LightGBM pipelines with non-negative clipping."""

    def __init__(self, name: str, estimator_type: str, params: Dict | None = None):
        self.name = name
        self.estimator_type = estimator_type
        self.params = params or {}
        self.pipeline: Pipeline | None = None
        self.feature_names_out_: List[str] = list(NUMERIC_FEATURE_COLUMNS) + list(CATEGORICAL_FEATURE_COLUMNS)

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame | None = None,
        y_val: pd.Series | None = None,
    ) -> "TabularForecaster":
        if self.estimator_type == "linear":
            self.pipeline = _build_linear_pipeline(alpha=float(self.params.get("alpha", 10.0)))
            self.pipeline.fit(X_train, y_train)
            return self

        preprocessor = _build_tree_preprocessor()
        X_tr_proc = preprocessor.fit_transform(X_train)
        y_tr_arr = np.asarray(y_train, dtype=float)

        if self.estimator_type == "random_forest":
            model = RandomForestRegressor(
                n_estimators=int(self.params.get("n_estimators", 200)),
                max_depth=self.params.get("max_depth", 14),
                min_samples_leaf=int(self.params.get("min_samples_leaf", 3)),
                max_features=self.params.get("max_features", 0.7),
                random_state=42,
                n_jobs=-1,
            )
            model.fit(X_tr_proc, y_tr_arr)
        elif self.estimator_type == "xgboost":
            model = XGBRegressor(
                n_estimators=int(self.params.get("n_estimators", 500)),
                learning_rate=float(self.params.get("learning_rate", 0.04)),
                max_depth=int(self.params.get("max_depth", 6)),
                subsample=float(self.params.get("subsample", 0.85)),
                colsample_bytree=float(self.params.get("colsample_bytree", 0.85)),
                reg_alpha=float(self.params.get("reg_alpha", 1.0)),
                reg_lambda=float(self.params.get("reg_lambda", 5.0)),
                objective="reg:squarederror",
                random_state=42,
                n_jobs=-1,
                early_stopping_rounds=30 if X_val is not None else None,
            )
            if X_val is not None and y_val is not None:
                X_v_proc = preprocessor.transform(X_val)
                model.fit(X_tr_proc, y_tr_arr, eval_set=[(X_v_proc, np.asarray(y_val, dtype=float))], verbose=False)
            else:
                model.fit(X_tr_proc, y_tr_arr)
        elif self.estimator_type == "lightgbm":
            model = LGBMRegressor(
                n_estimators=int(self.params.get("n_estimators", 600)),
                learning_rate=float(self.params.get("learning_rate", 0.04)),
                num_leaves=int(self.params.get("num_leaves", 31)),
                min_child_samples=int(self.params.get("min_child_samples", 20)),
                subsample=float(self.params.get("subsample", 0.85)),
                colsample_bytree=float(self.params.get("colsample_bytree", 0.85)),
                reg_alpha=float(self.params.get("reg_alpha", 0.5)),
                reg_lambda=float(self.params.get("reg_lambda", 2.0)),
                random_state=42,
                n_jobs=-1,
                verbose=-1,
            )
            if X_val is not None and y_val is not None:
                import lightgbm as lgb

                X_v_proc = preprocessor.transform(X_val)
                model.fit(
                    X_tr_proc,
                    y_tr_arr,
                    eval_set=[(X_v_proc, np.asarray(y_val, dtype=float))],
                    callbacks=[lgb.early_stopping(30, verbose=False)],
                )
            else:
                model.fit(X_tr_proc, y_tr_arr)
        else:
            raise ValueError(f"Unknown estimator_type: {self.estimator_type}")

        self.pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("regressor", model)])
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.pipeline is None:
            raise RuntimeError(f"Model '{self.name}' must be fitted before calling predict().")
        preds = self.pipeline.predict(X)
        return np.clip(np.asarray(preds, dtype=float), 0.0, None)

    def get_feature_importance(self) -> Dict[str, float]:
        """Extract normalized feature importance or absolute coefficient magnitudes."""
        if self.pipeline is None:
            return {}
        reg = self.pipeline.named_steps["regressor"]
        if hasattr(reg, "feature_importances_"):
            importances = np.asarray(reg.feature_importances_, dtype=float)
            total = importances.sum() or 1.0
            return {
                name: round(float(val / total), 5)
                for name, val in sorted(zip(self.feature_names_out_, importances), key=lambda x: -x[1])
            }
        if hasattr(reg, "coef_"):
            pre = self.pipeline.named_steps["preprocessor"]
            feat_names = list(pre.get_feature_names_out())
            coefs = np.abs(np.asarray(reg.coef_, dtype=float))
            total = coefs.sum() or 1.0
            return {
                name: round(float(val / total), 5)
                for name, val in sorted(zip(feat_names, coefs), key=lambda x: -x[1])[:20]
            }
        return {}


@dataclass
class EnsembleForecaster:
    """Convex validation-weighted ensemble over fitted base forecasters."""

    models: Dict[str, TabularForecaster]
    weights: Dict[str, float]
    residual_std: float = 0.0
    name: str = "weighted_ensemble"

    @classmethod
    def fit_weights_on_validation(
        cls,
        models: Dict[str, TabularForecaster],
        X_val: pd.DataFrame,
        y_val: pd.Series,
    ) -> Tuple["EnsembleForecaster", Dict[str, float]]:
        """Learn optimal convex combination weights strictly on validation data (never test data)."""
        model_names = list(models.keys())
        val_preds = np.column_stack([models[m].predict(X_val) for m in model_names])
        y_true = np.asarray(y_val, dtype=float)
        n_models = len(model_names)

        def loss_fn(w: np.ndarray) -> float:
            blended = val_preds @ w
            return float(np.mean((y_true - blended) ** 2))

        init_w = np.ones(n_models) / n_models
        bounds = [(0.0, 1.0)] * n_models
        constraints = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}
        res = minimize(loss_fn, init_w, method="SLSQP", bounds=bounds, constraints=constraints)

        opt_w = res.x if res.success else init_w
        opt_w = np.clip(opt_w, 0.0, 1.0)
        opt_w = opt_w / np.sum(opt_w)

        weights = {m: round(float(w), 4) for m, w in zip(model_names, opt_w)}
        # Compute simple average RMSE vs weighted RMSE on validation for transparency
        simple_pred = np.mean(val_preds, axis=1)
        weighted_pred = val_preds @ opt_w
        comparison = {
            "simple_avg_val_rmse": round(float(np.sqrt(np.mean((y_true - simple_pred) ** 2))), 4),
            "weighted_val_rmse": round(float(np.sqrt(np.mean((y_true - weighted_pred) ** 2))), 4),
        }
        residual_std = float(np.std(y_true - weighted_pred, ddof=1))
        logger.info("Validation ensemble weights: %s | %s", weights, comparison)
        return cls(models=models, weights=weights, residual_std=residual_std), comparison

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        blended = np.zeros(len(X), dtype=float)
        for m, w in self.weights.items():
            if w > 0:
                blended += w * self.models[m].predict(X)
        return np.clip(blended, 0.0, None)
