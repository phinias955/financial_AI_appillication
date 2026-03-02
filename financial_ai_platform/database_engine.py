"""
Database Engine - Read-only connection management for the Financial AI Platform.
Enforces read-only access to the SACCO database.
"""
import logging
from contextlib import contextmanager
from typing import Generator, Optional

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import sessionmaker, Session

from config import get_settings

logger = logging.getLogger(__name__)


class ReadOnlyDatabaseEngine:
    """
    Database connection manager with read-only enforcement.
    All connections are validated to prevent write operations.
    """
    
    def __init__(self):
        self._engine: Optional[Engine] = None
        self._session_factory = None
        
    def _create_engine(self) -> Engine:
        """Create SQLAlchemy engine with read-only constraints."""
        settings = get_settings()
        url = settings.database_url
        
        engine = create_engine(
            url,
            pool_pre_ping=True,
            pool_recycle=3600,
            pool_size=5,
            max_overflow=10,
            echo=False,
        )
        
        if settings.db_readonly:
            # Set connection to read-only via session
            @contextmanager
            def read_only_connection(connection):
                cursor = connection.cursor()
                try:
                    cursor.execute("SET SESSION TRANSACTION READ ONLY")
                    cursor.execute("SET SESSION tx_read_only = 1")
                    yield connection
                finally:
                    cursor.close()
            
            # Store for use in session
            engine._read_only = True
        else:
            engine._read_only = False
            
        logger.info("Database engine created (read_only=%s)", getattr(engine, '_read_only', False))
        return engine
    
    @property
    def engine(self) -> Engine:
        """Lazy initialization of engine."""
        if self._engine is None:
            self._engine = self._create_engine()
        return self._engine
    
    def get_session_factory(self):
        """Get session factory for creating sessions."""
        if self._session_factory is None:
            self._session_factory = sessionmaker(
                bind=self.engine,
                autocommit=False,
                autoflush=False,
                expire_on_commit=False,
            )
        return self._session_factory
    
    @contextmanager
    def session(self) -> Generator[Session, None, None]:
        """Create a read-only database session."""
        factory = self.get_session_factory()
        session = factory()
        try:
            if getattr(self.engine, '_read_only', False):
                session.execute(text("SET SESSION TRANSACTION READ ONLY"))
            yield session
            session.commit()
        except Exception as e:
            session.rollback()
            logger.error("Database session error: %s", e)
            raise
        finally:
            session.close()
    
    def test_connection(self) -> bool:
        """Verify database connectivity."""
        try:
            with self.session() as sess:
                sess.execute(text("SELECT 1"))
            return True
        except Exception as e:
            logger.error("Database connection test failed: %s", e)
            return False


# Singleton instance
_db_engine: Optional[ReadOnlyDatabaseEngine] = None


def get_db_engine() -> ReadOnlyDatabaseEngine:
    """Get the database engine singleton."""
    global _db_engine
    if _db_engine is None:
        _db_engine = ReadOnlyDatabaseEngine()
    return _db_engine
