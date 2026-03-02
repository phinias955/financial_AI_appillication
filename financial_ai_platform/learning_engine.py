"""
Continuous Learning Engine - Periodic model retraining and adaptive thresholds.
Enables the system to evolve as financial patterns change.
"""
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.interval import IntervalTrigger

from config import get_settings
from data_profiler import get_data_profiler
from fraud_ml_engine import get_fraud_ml_engine
from fraud_graph_engine import get_fraud_graph_engine
from schema_intelligence import get_schema_intelligence

logger = logging.getLogger(__name__)


class LearningEngine:
    """
    Manages scheduled retraining and adaptive threshold updates.
    Runs in background to keep models current.
    """
    
    def __init__(self):
        self._scheduler: Optional[BackgroundScheduler] = None
        self._last_retrain: Optional[datetime] = None
        self._last_profiling: Optional[datetime] = None
        self._models_dir = Path("data/models")
        self._models_dir.mkdir(parents=True, exist_ok=True)
        
    def retrain_ml_models(self) -> Dict[str, Any]:
        """Retrain Isolation Forest and DBSCAN with fresh data."""
        results = {"success": False, "timestamp": datetime.utcnow().isoformat(), "details": {}}
        
        try:
            ml_engine = get_fraud_ml_engine()
            ml_engine.train_isolation_forest()
            results["details"]["isolation_forest"] = "trained"
            
            ml_engine.train_dbscan()
            results["details"]["dbscan"] = "trained"
            
            results["success"] = True
            self._last_retrain = datetime.utcnow()
            logger.info("ML models retrained successfully")
        except Exception as e:
            results["error"] = str(e)
            logger.error("ML retraining failed: %s", e)
            
        return results
        
    def update_data_profiles(self) -> Dict[str, Any]:
        """Refresh data profiling and anomaly thresholds."""
        results = {"success": False, "timestamp": datetime.utcnow().isoformat()}
        
        try:
            profiler = get_data_profiler()
            profiler.run_full_profiling()
            results["success"] = True
            self._last_profiling = datetime.utcnow()
            logger.info("Data profiles updated")
        except Exception as e:
            results["error"] = str(e)
            logger.error("Profiling update failed: %s", e)
            
        return results
        
    def invalidate_schema_cache(self) -> None:
        """Force schema rediscovery on next access."""
        get_schema_intelligence().invalidate_cache()
        logger.info("Schema cache invalidated")
        
    def run_full_learning_cycle(self) -> Dict[str, Any]:
        """Execute complete learning cycle: schema refresh, profiling, retraining."""
        self.invalidate_schema_cache()
        
        schema = get_schema_intelligence()
        schema.discover_schema(force_refresh=True)
        
        profiling = self.update_data_profiles()
        retraining = self.retrain_ml_models()
        
        return {
            "timestamp": datetime.utcnow().isoformat(),
            "profiling": profiling,
            "retraining": retraining,
            "schema_refreshed": True,
        }
        
    def start_scheduler(self) -> None:
        """Start the background scheduler for periodic updates."""
        if self._scheduler and self._scheduler.running:
            return
            
        settings = get_settings()
        interval_hours = settings.model_retrain_interval_hours
        
        self._scheduler = BackgroundScheduler()
        self._scheduler.add_job(
            self.retrain_ml_models,
            IntervalTrigger(hours=interval_hours),
            id="retrain_ml",
        )
        self._scheduler.add_job(
            self.update_data_profiles,
            IntervalTrigger(hours=max(1, interval_hours // 2)),
            id="update_profiles",
        )
        self._scheduler.start()
        logger.info("Learning engine scheduler started (retrain every %d hours)", interval_hours)
        
    def stop_scheduler(self) -> None:
        """Stop the background scheduler."""
        if self._scheduler:
            self._scheduler.shutdown()
            self._scheduler = None
            logger.info("Learning engine scheduler stopped")


_learning_engine: Optional[LearningEngine] = None


def get_learning_engine() -> LearningEngine:
    """Get the learning engine singleton."""
    global _learning_engine
    if _learning_engine is None:
        _learning_engine = LearningEngine()
    return _learning_engine
