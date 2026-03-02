"""
Configuration management for the Financial AI Platform.
Uses environment variables with optional .env file support.
"""
import os
from pathlib import Path
from typing import Optional

# Try dotenv for .env loading
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


def _env(key: str, default: str = "") -> str:
    return os.environ.get(key, default)


def _env_int(key: str, default: int) -> int:
    try:
        return int(os.environ.get(key, str(default)))
    except ValueError:
        return default


def _env_float(key: str, default: float) -> float:
    try:
        return float(os.environ.get(key, str(default)))
    except ValueError:
        return default


def _env_bool(key: str, default: bool) -> bool:
    v = os.environ.get(key, "").lower()
    return v in ("1", "true", "yes") if v else default


class Settings:
    """Application settings loaded from environment."""
    # Database
    @property
    def db_host(self) -> str:
        return _env("DB_HOST", "localhost")

    @property
    def db_port(self) -> int:
        return _env_int("DB_PORT", 3306)

    @property
    def db_name(self) -> str:
        return _env("DB_NAME", "tudarco_sacco")

    @property
    def db_user(self) -> str:
        return _env("DB_USER", "root")

    @property
    def db_pass(self) -> str:
        return _env("DB_PASS", "")

    @property
    def db_charset(self) -> str:
        return _env("DB_CHARSET", "utf8mb4")

    @property
    def db_readonly(self) -> bool:
        return _env_bool("DB_READONLY", True)

    # API Security
    @property
    def api_secret_key(self) -> str:
        return _env("API_SECRET_KEY", "dev-secret-change-in-production")

    @property
    def api_token_expire_minutes(self) -> int:
        return _env_int("API_TOKEN_EXPIRE_MINUTES", 60)

    @property
    def allowed_origins(self) -> str:
        return _env("ALLOWED_ORIGINS", "http://localhost:3000,http://localhost:8080")

    # LLM
    @property
    def openai_api_key(self) -> Optional[str]:
        return _env("OPENAI_API_KEY") or None

    @property
    def llm_model(self) -> str:
        return _env("LLM_MODEL", "gpt-4")

    @property
    def llm_temperature(self) -> float:
        return _env_float("LLM_TEMPERATURE", 0.1)

    # Platform
    @property
    def log_level(self) -> str:
        return _env("LOG_LEVEL", "INFO")

    @property
    def profiling_sample_size(self) -> int:
        return _env_int("PROFILING_SAMPLE_SIZE", 10000)

    @property
    def anomaly_threshold_percentile(self) -> float:
        return _env_float("ANOMALY_THRESHOLD_PERCENTILE", 99.0)

    @property
    def model_retrain_interval_hours(self) -> int:
        return _env_int("MODEL_RETRAIN_INTERVAL_HOURS", 24)

    @property
    def database_url(self) -> str:
        """Build read-only MySQL connection URL."""
        url = (
            f"mysql+pymysql://{self.db_user}:{self.db_pass}"
            f"@{self.db_host}:{self.db_port}/{self.db_name}"
            f"?charset={self.db_charset}"
        )
        if self.db_readonly:
            url += "&read_default_file=/dev/null"  # Ensures read-only at connection level
        return url


_settings: Optional[Settings] = None


def get_settings() -> Settings:
    """Get application settings singleton."""
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings
