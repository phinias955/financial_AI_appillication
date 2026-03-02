"""
Machine Learning Fraud Detection Engine - Unsupervised anomaly detection
using Isolation Forest, DBSCAN, and Autoencoders.
"""
import json
import logging
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sqlalchemy import text
from sklearn.ensemble import IsolationForest
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler

from config import get_settings
from database_engine import get_db_engine
from schema_intelligence import get_schema_intelligence

logger = logging.getLogger(__name__)


@dataclass
class MLRiskScore:
    """ML-derived risk score."""
    entity_id: str
    entity_type: str
    transaction_risk_score: float
    anomaly_score: float
    cluster: Optional[int]
    is_anomaly: bool


class FraudMLEngine:
    """
    Unsupervised ML fraud detection using Isolation Forest, DBSCAN, and optional Autoencoder.
    Learns patterns from historical data and flags abnormal behavior.
    """
    
    def __init__(self):
        self._scaler: Optional[StandardScaler] = None
        self._iso_forest: Optional[IsolationForest] = None
        self._dbscan: Optional[DBSCAN] = None
        self._autoencoder = None  # Optional PyTorch model
        self._models_dir = Path("data/models")
        self._models_dir.mkdir(parents=True, exist_ok=True)
        self._feature_columns: List[str] = []
        self._id_column: str = "id"
        
    def _fetch_transaction_features(
        self,
        table: str,
        limit: int = 50000,
    ) -> Tuple[pd.DataFrame, Optional[pd.DataFrame]]:
        """Fetch transaction data and extract features."""
        schema_intel = get_schema_intelligence()
        schema = schema_intel.discover_schema()
        
        cols = schema.get("columns", {}).get(table, [])
        col_names = [c["name"] for c in cols] if cols else []
        
        amount_col = next((c for c in col_names if "amount" in c.lower()), None)
        date_col = next((c for c in col_names if "date" in c or "created" in c), None)
        member_col = next((c for c in col_names if "member" in c.lower()), None)
        id_col = next((c for c in col_names if c == "id" or c.endswith("_id")), col_names[0])
        
        select_cols = [id_col, amount_col] if amount_col else [id_col]
        if date_col:
            select_cols.append(date_col)
        if member_col:
            select_cols.append(member_col)
            
        select_cols = [c for c in select_cols if c]
        col_list = ", ".join(f"`{c}`" for c in select_cols)
        
        try:
            with get_db_engine().session() as sess:
                df = pd.read_sql(
                    text(f"SELECT {col_list} FROM `{table}` WHERE `{amount_col}` IS NOT NULL LIMIT {limit}"),
                    sess.connection(),
                )
        except Exception as e:
            logger.warning("Could not fetch transactions from %s: %s", table, e)
            return pd.DataFrame(), pd.DataFrame()
            
        if df.empty or amount_col not in df.columns:
            return pd.DataFrame(), pd.DataFrame()
            
        # Build features
        df["amount"] = pd.to_numeric(df[amount_col], errors="coerce").fillna(0)
        df["amount_abs"] = np.abs(df["amount"])
        df["amount_log"] = np.log1p(df["amount_abs"])
        
        if date_col and date_col in df.columns:
            df["date"] = pd.to_datetime(df[date_col], errors="coerce")
            df["hour"] = df["date"].dt.hour
            df["day_of_week"] = df["date"].dt.dayofweek
            df["day_of_month"] = df["date"].dt.day
            features = ["amount_log", "hour", "day_of_week", "day_of_month"]
        else:
            features = ["amount_log"]
            
        if member_col and member_col in df.columns:
            # Transaction count per member
            member_counts = df[member_col].value_counts()
            df["member_tx_count"] = df[member_col].map(member_counts)
            df["member_tx_count_log"] = np.log1p(df["member_tx_count"])
            features.extend(["member_tx_count_log"])
            
        self._feature_columns = features
        self._id_column = id_col
        
        feature_df = df[features].fillna(0) if features else pd.DataFrame()
        return df, feature_df
        
    def train_isolation_forest(
        self,
        contamination: float = 0.01,
        n_estimators: int = 100,
    ) -> None:
        """Train Isolation Forest for anomaly detection."""
        schema = get_schema_intelligence()
        tables = schema.get_transaction_tables()
        
        if not tables:
            logger.warning("No transaction tables found for ML training")
            return
            
        all_features = []
        all_ids = []
        all_members = []
        
        for table in tables:
            df, features = self._fetch_transaction_features(table)
            if features is not None and not features.empty:
                all_features.append(features)
                all_ids.extend(df[self._id_column].astype(str).tolist())
                if "member_id" in df.columns or "memberId" in df.columns:
                    mc = "member_id" if "member_id" in df.columns else "memberId"
                    all_members.extend(df[mc].astype(str).tolist())
                else:
                    all_members.extend([""] * len(df))
                    
        if not all_features:
            return
            
        X = pd.concat(all_features, ignore_index=True)
        X = X.fillna(0).replace([np.inf, -np.inf], 0)
        
        self._scaler = StandardScaler()
        X_scaled = self._scaler.fit_transform(X)
        
        self._iso_forest = IsolationForest(
            contamination=contamination,
            n_estimators=n_estimators,
            random_state=42,
        )
        self._iso_forest.fit(X_scaled)
        
        # Persist model
        model_path = self._models_dir / "isolation_forest.pkl"
        with open(model_path, "wb") as f:
            pickle.dump({
                "model": self._iso_forest,
                "scaler": self._scaler,
                "features": self._feature_columns,
            }, f)
            
        logger.info("Isolation Forest trained on %d samples", len(X))
        
    def train_dbscan(self, eps: float = 0.5, min_samples: int = 5) -> None:
        """Train DBSCAN for clustering anomalies."""
        schema = get_schema_intelligence()
        tables = schema.get_transaction_tables()
        
        if not tables:
            return
            
        all_features = []
        for table in tables:
            _, features = self._fetch_transaction_features(table)
            if features is not None and not features.empty:
                all_features.append(features)
                
        if not all_features:
            return
            
        X = pd.concat(all_features, ignore_index=True)
        X = X.fillna(0).replace([np.inf, -np.inf], 0)
        
        if self._scaler is None:
            self._scaler = StandardScaler()
            X_scaled = self._scaler.fit_transform(X)
        else:
            X_scaled = self._scaler.transform(X)
            
        self._dbscan = DBSCAN(eps=eps, min_samples=min_samples, n_jobs=-1)
        self._dbscan.fit(X_scaled)
        
        logger.info("DBSCAN trained: %d clusters", len(set(self._dbscan.labels_) - {-1}))
        
    def predict_anomalies(
        self,
        table: Optional[str] = None,
        limit: int = 10000,
    ) -> List[MLRiskScore]:
        """Predict anomaly scores for transactions."""
        if self._iso_forest is None:
            self.train_isolation_forest()
            
        if self._iso_forest is None:
            return []
            
        schema = get_schema_intelligence()
        tables = table and [table] or schema.get_transaction_tables()
        
        results = []
        for tbl in tables or []:
            df, features = self._fetch_transaction_features(tbl, limit=limit)
            if features is None or features.empty:
                continue

            avail_cols = [c for c in self._feature_columns if c in features.columns]
            if not avail_cols:
                avail_cols = list(features.columns)
            X = features[avail_cols].fillna(0).replace([np.inf, -np.inf], 0)
            X_scaled = self._scaler.transform(X)
            
            preds = self._iso_forest.predict(X_scaled)  # -1 = anomaly
            scores = -self._iso_forest.score_samples(X_scaled)  # Higher = more anomalous
            
            # Normalize to 0-1
            min_s, max_s = scores.min(), scores.max()
            if max_s > min_s:
                norm_scores = (scores - min_s) / (max_s - min_s)
            else:
                norm_scores = np.zeros_like(scores)
                
            dbscan_labels = self._dbscan.labels_ if self._dbscan is not None else []
            for i in range(len(df)):
                entity_id = str(df.iloc[i][self._id_column])
                cluster = dbscan_labels[i] if i < len(dbscan_labels) else None
                results.append(MLRiskScore(
                    entity_id=entity_id,
                    entity_type="transaction",
                    transaction_risk_score=round(float(norm_scores[i]), 4),
                    anomaly_score=round(float(scores[i]), 4),
                    cluster=cluster,
                    is_anomaly=preds[i] == -1,
                ))
                
        return results
        
    def compute_member_risk_scores(self) -> Dict[str, float]:
        """Aggregate transaction risk into member risk scores."""
        scores = self.predict_anomalies(limit=20000)
        
        member_risks: Dict[str, List[float]] = {}
        for s in scores:
            # Entity ID might be transaction ID - we need member from data
            # For now, use entity_id as proxy when we have member-level aggregation
            member_risks.setdefault(s.entity_id, []).append(s.transaction_risk_score)
            
        return {
            m: round(max(vals), 4) for m, vals in member_risks.items()
        }
        
    def compute_account_risk_scores(self) -> Dict[str, float]:
        """Compute account-level risk scores (proxy via transaction aggregation)."""
        return self.compute_member_risk_scores()  # Same logic when account=member
        
    def load_model(self) -> bool:
        """Load persisted model if exists."""
        path = self._models_dir / "isolation_forest.pkl"
        if not path.exists():
            return False
        try:
            with open(path, "rb") as f:
                data = pickle.load(f)
            self._iso_forest = data["model"]
            self._scaler = data["scaler"]
            self._feature_columns = data.get("features", [])
            return True
        except Exception as e:
            logger.warning("Could not load model: %s", e)
            return False
            
    def run_full_analysis(self) -> Dict[str, Any]:
        """Run complete ML fraud analysis."""
        if not self.load_model():
            self.train_isolation_forest()
            if self._iso_forest:
                self.train_dbscan()
                
        predictions = self.predict_anomalies(limit=15000)
        member_risks = self.compute_member_risk_scores()
        account_risks = self.compute_account_risk_scores()
        
        anomalies = [p for p in predictions if p.is_anomaly]
        high_risk = [p for p in predictions if p.transaction_risk_score >= 0.7]
        
        return {
            "transaction_risk_scores": [p.__dict__ for p in predictions[:100]],
            "anomalies_detected": len(anomalies),
            "high_risk_transactions": [p.__dict__ for p in high_risk[:50]],
            "member_risk_scores": dict(list(member_risks.items())[:50]),
            "account_risk_scores": dict(list(account_risks.items())[:50]) if account_risks else {},
        }


_fraud_ml: Optional[FraudMLEngine] = None


def get_fraud_ml_engine() -> FraudMLEngine:
    """Get the ML fraud engine singleton."""
    global _fraud_ml
    if _fraud_ml is None:
        _fraud_ml = FraudMLEngine()
    return _fraud_ml
