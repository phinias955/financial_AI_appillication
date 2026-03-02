"""
Schema Intelligence Engine - Automatic database schema discovery and analysis.
Learns table relationships, identifies financial entities, and builds relationship graphs.
"""
import logging
from typing import Any, Dict, List, Optional, Set, Tuple

import networkx as nx
from sqlalchemy import inspect, text

from database_engine import get_db_engine

logger = logging.getLogger(__name__)

# Financial entity patterns for automatic identification
FINANCIAL_ENTITY_PATTERNS = {
    "members": ["member", "user", "customer", "client", "borrower", "saver"],
    "accounts": ["account", "savings", "deposit", "share"],
    "transactions": ["transaction", "transfer", "payment", "withdrawal", "deposit", "entry"],
    "loans": ["loan", "lending", "credit"],
    "amounts": ["amount", "balance", "debit", "credit", "principal", "interest"],
    "dates": ["date", "created", "updated", "timestamp"],
    "identifiers": ["id", "no", "number", "code", "reference"],
}


class SchemaIntelligence:
    """
    Autonomous schema discovery and relationship analysis engine.
    Dynamically adapts when tables or fields change.
    """
    
    def __init__(self):
        self._schema_cache: Optional[Dict[str, Any]] = None
        self._relationship_graph: Optional[nx.DiGraph] = None
        self._financial_entities: Optional[Dict[str, List[str]]] = None
        
    def _classify_column(self, table_name: str, column_name: str) -> Optional[str]:
        """Classify a column into a financial entity type."""
        combined = f"{table_name} {column_name}".lower()
        for entity_type, patterns in FINANCIAL_ENTITY_PATTERNS.items():
            if any(p in combined for p in patterns):
                return entity_type
        return None
    
    def discover_schema(self, force_refresh: bool = False) -> Dict[str, Any]:
        """
        Discover and analyze the complete database schema.
        Uses SQLAlchemy metadata inspection.
        """
        if self._schema_cache and not force_refresh:
            return self._schema_cache
            
        engine = get_db_engine().engine
        inspector = inspect(engine)
        
        schema = {
            "tables": [],
            "columns": {},
            "primary_keys": {},
            "foreign_keys": [],
            "indexes": {},
        }
        
        try:
            tables = inspector.get_table_names()
            
            for table in tables:
                schema["tables"].append(table)
                
                # Column details
                columns = inspector.get_columns(table)
                schema["columns"][table] = [
                    {
                        "name": col["name"],
                        "type": str(col["type"]) if col.get("type") else "unknown",
                        "nullable": col.get("nullable", True),
                        "classified_as": self._classify_column(table, col["name"]),
                    }
                    for col in columns
                ]
                
                # Primary keys
                pk = inspector.get_pk_constraint(table)
                if pk and pk.get("constrained_columns"):
                    schema["primary_keys"][table] = pk["constrained_columns"]
                    
                # Foreign keys
                fks = inspector.get_foreign_keys(table)
                for fk in fks:
                    schema["foreign_keys"].append({
                        "table": table,
                        "columns": fk.get("constrained_columns", []),
                        "referred_table": fk.get("referred_table", ""),
                        "referred_columns": fk.get("referred_columns", []),
                    })
                    
                # Indexes
                indexes = inspector.get_indexes(table)
                schema["indexes"][table] = [
                    {"name": idx.get("name"), "columns": idx.get("column_names", [])}
                    for idx in indexes
                ]
                
            self._schema_cache = schema
            self._build_relationship_graph()
            self._identify_financial_entities()
            
            logger.info(
                "Schema discovered: %d tables, %d foreign keys",
                len(tables),
                len(schema["foreign_keys"]),
            )
            
        except Exception as e:
            logger.error("Schema discovery failed: %s", e)
            raise
            
        return schema
    
    def _build_relationship_graph(self) -> None:
        """Build a directed graph of table relationships."""
        if not self._schema_cache:
            return
            
        G = nx.DiGraph()
        
        for table in self._schema_cache["tables"]:
            G.add_node(table, node_type="table")
            
        for fk in self._schema_cache["foreign_keys"]:
            src = fk["table"]
            tgt = fk["referred_table"]
            if tgt in G:
                G.add_edge(src, tgt, columns=fk["columns"], referred=fk["referred_columns"])
                
        self._relationship_graph = G
        logger.debug("Relationship graph built: %d nodes, %d edges", G.number_of_nodes(), G.number_of_edges())
        
    def _identify_financial_entities(self) -> None:
        """Identify tables and columns that represent financial entities."""
        if not self._schema_cache:
            return
            
        entities: Dict[str, List[str]] = {k: [] for k in FINANCIAL_ENTITY_PATTERNS}
        
        for table, columns in self._schema_cache["columns"].items():
            for col_info in columns:
                entity_type = col_info.get("classified_as")
                if entity_type:
                    full_ref = f"{table}.{col_info['name']}"
                    if full_ref not in entities[entity_type]:
                        entities[entity_type].append(full_ref)
                        
            # Also classify whole tables
            table_lower = table.lower()
            for entity_type, patterns in FINANCIAL_ENTITY_PATTERNS.items():
                if any(p in table_lower for p in patterns) and table not in entities[entity_type]:
                    entities[entity_type].append(table)
                    
        self._financial_entities = entities
        
    def get_relationship_graph(self, refresh: bool = False) -> nx.DiGraph:
        """Get the table relationship graph."""
        if refresh or self._relationship_graph is None:
            self.discover_schema(force_refresh=refresh)
        return self._relationship_graph or nx.DiGraph()
        
    def get_financial_entities(self, refresh: bool = False) -> Dict[str, List[str]]:
        """Get identified financial entity mappings."""
        if refresh or self._financial_entities is None:
            self.discover_schema(force_refresh=refresh)
        return self._financial_entities or {}
        
    def get_transaction_tables(self) -> List[str]:
        """Find tables likely containing transaction data."""
        entities = self.get_financial_entities()
        return [
            e for e in entities.get("transactions", [])
            if "." not in e  # Full table names only
        ] or [t for t in self._schema_cache.get("tables", []) 
              if "transaction" in t.lower() or "transfer" in t.lower()]
        
    def get_member_tables(self) -> List[str]:
        """Find tables likely containing member data."""
        entities = self.get_financial_entities()
        return [
            e for e in entities.get("members", [])
            if "." not in e
        ] or [t for t in self._schema_cache.get("tables", [])
              if "member" in t.lower() or "user" in t.lower()]
        
    def get_amount_columns(self, table: str) -> List[str]:
        """Get columns in a table that likely contain amounts."""
        columns = self._schema_cache.get("columns", {}).get(table, [])
        return [
            c["name"] for c in columns
            if c.get("classified_as") == "amounts"
            or "amount" in c["name"].lower()
            or "balance" in c["name"].lower()
            or "debit" in c["name"].lower()
            or "credit" in c["name"].lower()
        ]
        
    def invalidate_cache(self) -> None:
        """Invalidate schema cache to force rediscovery on next access."""
        self._schema_cache = None
        self._relationship_graph = None
        self._financial_entities = None
        logger.info("Schema cache invalidated")


# Singleton
_schema_intel: Optional[SchemaIntelligence] = None


def get_schema_intelligence() -> SchemaIntelligence:
    """Get the schema intelligence singleton."""
    global _schema_intel
    if _schema_intel is None:
        _schema_intel = SchemaIntelligence()
    return _schema_intel
