"""
Data Profiling Engine - Statistical profiling and anomaly baseline learning.
Builds profiles for transaction amounts, daily patterns, and member activity.
"""
import logging
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sqlalchemy import text

from config import get_settings
from database_engine import get_db_engine
from schema_intelligence import get_schema_intelligence

logger = logging.getLogger(__name__)


@dataclass
class ColumnProfile:
    """Statistical profile for a numeric column."""
    column: str
    table: str
    count: int
    mean: float
    std: float
    min_val: float
    max_val: float
    median: float
    q25: float
    q75: float
    q99: float
    null_count: int
    unique_count: int


@dataclass
class DistributionProfile:
    """Frequency distribution profile."""
    name: str
    buckets: Dict[str, float]
    outlier_threshold_high: float
    outlier_threshold_low: float


class DataProfiler:
    """
    Autonomous financial data profiling engine.
    Learns statistical characteristics and anomaly thresholds.
    """
    
    def __init__(self):
        self._profiles: Dict[str, Any] = {}
        self._profiles_dir = Path("data/profiles")
        self._profiles_dir.mkdir(parents=True, exist_ok=True)
        
    def _get_sample_query(self, table: str, columns: List[str], limit: int) -> str:
        """Build a sampling query for large tables."""
        col_list = ", ".join(f"`{c}`" for c in columns)
        return f"SELECT {col_list} FROM `{table}` LIMIT {limit}"
        
    def _fetch_table_data(
        self,
        table: str,
        columns: List[str],
        sample_size: Optional[int] = None,
    ) -> pd.DataFrame:
        """Fetch data from a table with optional sampling."""
        settings = get_settings()
        limit = sample_size or settings.profiling_sample_size
        
        try:
            with get_db_engine().session() as sess:
                query = self._get_sample_query(table, columns, limit)
                df = pd.read_sql(text(query), sess.connection())
                return df
        except Exception as e:
            logger.warning("Could not fetch %s.%s: %s", table, columns, e)
            return pd.DataFrame()
            
    def profile_numeric_columns(
        self,
        table: str,
        columns: Optional[List[str]] = None,
        sample_size: Optional[int] = None,
    ) -> List[ColumnProfile]:
        """Compute statistical profiles for numeric columns."""
        schema = get_schema_intelligence()
        target_columns = columns or schema.get_amount_columns(table)
        
        if not target_columns:
            # Fallback: get all columns and filter numeric
            all_cols = [c["name"] for c in schema.discover_schema()["columns"].get(table, [])]
            target_columns = all_cols
            
        df = self._fetch_table_data(table, target_columns, sample_size)
        if df.empty:
            return []
            
        profiles = []
        for col in target_columns:
            if col not in df.columns or not pd.api.types.is_numeric_dtype(df[col]):
                continue
                
            series = df[col].dropna()
            if series.empty or len(series) < 5:
                continue
                
            profiles.append(ColumnProfile(
                column=col,
                table=table,
                count=int(series.count()),
                mean=float(series.mean()),
                std=float(series.std()) if series.std() > 0 else 0.001,
                min_val=float(series.min()),
                max_val=float(series.max()),
                median=float(series.median()),
                q25=float(series.quantile(0.25)),
                q75=float(series.quantile(0.75)),
                q99=float(series.quantile(0.99)),
                null_count=int(df[col].isna().sum()),
                unique_count=int(series.nunique()),
            ))
            
        return profiles
        
    def build_transaction_amount_distribution(
        self,
        table: str,
        amount_column: str = "amount",
        sample_size: Optional[int] = None,
    ) -> DistributionProfile:
        """Build transaction amount distribution with anomaly thresholds."""
        schema = get_schema_intelligence()
        cols = schema.get_amount_columns(table)
        if amount_column not in cols and cols:
            amount_column = cols[0]
        elif not cols:
            cols = [amount_column]
            
        df = self._fetch_table_data(table, cols, sample_size)
        if df.empty or amount_column not in df.columns:
            return DistributionProfile(
                name=f"{table}.{amount_column}",
                buckets={},
                outlier_threshold_high=0,
                outlier_threshold_low=0,
            )
            
        series = pd.to_numeric(df[amount_column], errors="coerce").dropna()
        if series.empty:
            return DistributionProfile(
                name=f"{table}.{amount_column}",
                buckets={},
                outlier_threshold_high=0,
                outlier_threshold_low=0,
            )
            
        percentile = get_settings().anomaly_threshold_percentile
        high = float(series.quantile(percentile / 100))
        low = float(series.quantile((100 - percentile) / 100))
        
        # Bucket distribution
        buckets = {}
        for q in [0.1, 0.25, 0.5, 0.75, 0.9, 0.99]:
            buckets[f"p{int(q*100)}"] = float(series.quantile(q))
            
        profile = DistributionProfile(
            name=f"transaction_amount_{table}",
            buckets=buckets,
            outlier_threshold_high=high,
            outlier_threshold_low=low,
        )
        
        self._profiles["transaction_amount_distribution"] = profile
        return profile
        
    def build_daily_transaction_patterns(
        self,
        table: str,
        date_column: str = "created_at",
        amount_column: Optional[str] = None,
        sample_size: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Build daily transaction pattern baselines."""
        schema = get_schema_intelligence()
        date_col = date_column
        amount_col = amount_column or (schema.get_amount_columns(table) or ["amount"])[0]
        
        cols = list(set([date_col, amount_col]))
        df = self._fetch_table_data(table, cols, sample_size)
        
        if df.empty or date_col not in df.columns:
            return {}
            
        df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
        df = df.dropna(subset=[date_col])
        df["date"] = df[date_col].dt.date
        df["hour"] = df[date_col].dt.hour
        df["day_of_week"] = df[date_col].dt.dayofweek
        
        if amount_col in df.columns:
            df[amount_col] = pd.to_numeric(df[amount_col], errors="coerce")
            
        pattern = {
            "daily_volume": df.groupby("date").size().describe().to_dict(),
            "hourly_distribution": df.groupby("hour").size().to_dict(),
            "day_of_week_distribution": df.groupby("day_of_week").size().to_dict(),
        }
        
        if amount_col in df.columns:
            pattern["daily_amount_summary"] = (
                df.groupby("date")[amount_col].sum().describe().to_dict()
            )
            
        self._profiles["daily_transaction_patterns"] = pattern
        return pattern
        
    def build_member_activity_patterns(
        self,
        table: str,
        member_column: str = "member_id",
        date_column: str = "created_at",
        sample_size: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Build member activity pattern baselines."""
        cols = [member_column, date_column]
        df = self._fetch_table_data(table, cols, sample_size)
        
        if df.empty or member_column not in df.columns:
            return {}
            
        df[date_column] = pd.to_datetime(df[date_column], errors="coerce")
        df = df.dropna(subset=[date_column])
        
        agg_col = "id" if "id" in df.columns else member_column
        activity = df.groupby(member_column).agg(
            transaction_count=(agg_col, "count"),
            first_activity=(date_column, "min"),
            last_activity=(date_column, "max"),
        )
        
        pattern = {
            "member_transaction_counts": activity["transaction_count"].describe().to_dict(),
            "transactions_per_member": activity["transaction_count"].to_dict(),
        }
        
        self._profiles["member_activity_patterns"] = pattern
        return pattern
        
    def get_outlier_thresholds(self, profile_name: str) -> tuple:
        """Get high/low outlier thresholds for a profile."""
        profile = self._profiles.get(profile_name)
        if profile and hasattr(profile, "outlier_threshold_high"):
            return profile.outlier_threshold_low, profile.outlier_threshold_high
        return 0, float("inf")
        
    def detect_outliers(
        self,
        values: np.ndarray,
        profile: Optional[ColumnProfile] = None,
        n_std: float = 3.0,
    ) -> np.ndarray:
        """Detect outliers based on statistical baseline."""
        if values.size == 0:
            return np.array([])
            
        if profile:
            mean, std = profile.mean, profile.std
        else:
            mean, std = np.mean(values), np.std(values)
            
        if std == 0:
            return np.zeros_like(values, dtype=bool)
            
        z_scores = np.abs((values - mean) / std)
        return z_scores > n_std
        
    def run_full_profiling(self) -> Dict[str, Any]:
        """Run complete data profiling across discovered tables."""
        schema = get_schema_intelligence()
        schema.discover_schema()
        
        results = {
            "column_profiles": [],
            "transaction_amount_distribution": {},
            "daily_patterns": {},
            "member_patterns": {},
            "timestamp": datetime.utcnow().isoformat(),
        }
        
        transaction_tables = schema.get_transaction_tables()
        member_tables = schema.get_member_tables()
        
        for table in transaction_tables:
            try:
                profiles = self.profile_numeric_columns(table)
                results["column_profiles"].extend(
                    {p.column: p.__dict__ for p in profiles}
                )
                
                dist = self.build_transaction_amount_distribution(table)
                results["transaction_amount_distribution"][table] = {
                    "buckets": dist.buckets,
                    "outlier_high": dist.outlier_threshold_high,
                    "outlier_low": dist.outlier_threshold_low,
                }
                
                patterns = self.build_daily_transaction_patterns(table)
                results["daily_patterns"][table] = patterns
            except Exception as e:
                logger.warning("Profiling %s failed: %s", table, e)
                
        for table in member_tables:
            try:
                patterns = self.build_member_activity_patterns(table)
                results["member_patterns"][table] = patterns
            except Exception as e:
                logger.warning("Member profiling %s failed: %s", table, e)
                
        self._profiles["full"] = results
        return results
        
    def get_profiles(self) -> Dict[str, Any]:
        """Get cached profiling results."""
        return self._profiles


_profiler: Optional[DataProfiler] = None


def get_data_profiler() -> DataProfiler:
    """Get the data profiler singleton."""
    global _profiler
    if _profiler is None:
        _profiler = DataProfiler()
    return _profiler
