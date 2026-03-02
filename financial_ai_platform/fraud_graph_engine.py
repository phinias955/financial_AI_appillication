"""
Graph-Based Fraud Detection Engine - Models financial relationships as a graph
and detects fraud rings, circular flows, and suspicious clusters.
"""
import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

import networkx as nx
import pandas as pd
from sqlalchemy import text

from database_engine import get_db_engine
from schema_intelligence import get_schema_intelligence

logger = logging.getLogger(__name__)


@dataclass
class FraudRiskScore:
    """Fraud risk score for an entity."""
    entity_type: str
    entity_id: str
    score: float
    reasons: List[str] = field(default_factory=list)
    related_entities: List[str] = field(default_factory=list)


class FraudGraphEngine:
    """
    Graph-based fraud detection using network analysis.
    Detects circular money flows, fraud rings, and suspicious account clusters.
    """
    
    def __init__(self):
        self._graph: Optional[nx.DiGraph] = None
        self._risk_scores: Dict[str, float] = {}
        self._communities: Optional[Dict[int, List[str]]] = None
        
    def _build_transaction_graph(
        self,
        member_col: str = "member_id",
        account_col: Optional[str] = None,
        amount_col: str = "amount",
        date_col: Optional[str] = None,
        limit: int = 50000,
    ) -> nx.DiGraph:
        """Build a graph from transaction data."""
        schema = get_schema_intelligence()
        schema.discover_schema()
        
        G = nx.DiGraph()
        transaction_tables = schema.get_transaction_tables()
        
        if not transaction_tables:
            return G
            
        for table in transaction_tables:
            cols = [c["name"] for c in schema["columns"][table]]
            if member_col not in cols and "member_id" not in cols:
                member_col = next((c for c in cols if "member" in c.lower() or "user" in c.lower()), None)
            if not member_col:
                continue
                
            amount_col = next((c for c in cols if "amount" in c.lower() or "balance" in c.lower()), amount_col)
            select_cols = [member_col, amount_col]
            if "from_account" in cols or "to_account" in cols:
                select_cols.extend([c for c in ["from_account", "to_account", "account_id"] if c in cols])
                
            col_list = ", ".join(f"`{c}`" for c in select_cols)
            
            try:
                with get_db_engine().session() as sess:
                    query = text(f"SELECT {col_list} FROM `{table}` WHERE `{amount_col}` IS NOT NULL LIMIT {limit}")
                    df = pd.read_sql(query, sess.connection())
                    
                if df.empty:
                    continue
                    
                for _, row in df.iterrows():
                    member = str(row[member_col]) if pd.notna(row[member_col]) else None
                    amount = float(row[amount_col]) if pd.notna(row[amount_col]) else 1.0
                    
                    if member:
                        G.add_node(f"member_{member}", node_type="member")
                        
                    # Add edges for transfers if we have from/to
                    if "from_account" in df.columns and "to_account" in df.columns:
                        src = row.get("from_account") or row.get("account_id") or member
                        tgt = row.get("to_account") or member
                        if src and tgt:
                            src_id = f"account_{src}" if src != member else f"member_{member}"
                            tgt_id = f"account_{tgt}" if tgt != member else f"member_{member}"
                            G.add_node(src_id, node_type="account")
                            G.add_node(tgt_id, node_type="account")
                            if G.has_edge(src_id, tgt_id):
                                G[src_id][tgt_id]["weight"] = G[src_id][tgt_id].get("weight", 0) + amount
                                G[src_id][tgt_id]["count"] = G[src_id][tgt_id].get("count", 0) + 1
                            else:
                                G.add_edge(src_id, tgt_id, weight=amount, count=1)
                    else:
                        # Single node with transaction amount as attribute
                        if member:
                            G.nodes[f"member_{member}"]["total_amount"] = (
                                G.nodes[f"member_{member}"].get("total_amount", 0) + amount
                            )
                            G.nodes[f"member_{member}"]["tx_count"] = (
                                G.nodes[f"member_{member}"].get("tx_count", 0) + 1
                            )
                            
            except Exception as e:
                logger.warning("Could not build graph from %s: %s", table, e)
                
        self._graph = G
        return G
        
    def _build_member_transfer_graph(self, limit: int = 20000) -> nx.DiGraph:
        """Build graph from member-to-member transfers."""
        G = nx.DiGraph()
        schema = get_schema_intelligence()
        
        for table in schema.discover_schema()["tables"]:
            cols = [c["name"].lower() for c in schema["columns"].get(table, [])]
            from_members = [c for c in cols if "from" in c and ("member" in c or "sender" in c)]
            to_members = [c for c in cols if "to" in c and ("member" in c or "receiver" in c)]
            amount_col = next((c for c in cols if "amount" in c), None)
            
            if from_members and to_members and amount_col:
                try:
                    f, t = from_members[0], to_members[0]
                    with get_db_engine().session() as sess:
                        q = text(f"SELECT `{f}`, `{t}`, `{amount_col}` FROM `{table}` LIMIT {limit}")
                        df = pd.read_sql(q, sess.connection())
                        
                    for _, row in df.iterrows():
                        src = str(row[f]) if pd.notna(row[f]) else None
                        tgt = str(row[t]) if pd.notna(row[t]) else None
                        amt = float(row[amount_col]) if pd.notna(row[amount_col]) else 1
                        if src and tgt:
                            G.add_edge(f"m_{src}", f"m_{tgt}", weight=amt)
                            
                except Exception as e:
                    logger.debug("Transfer graph from %s: %s", table, e)
                    
        if G.number_of_nodes() > 0:
            self._graph = G
        return G
        
    def detect_circular_flows(self, max_cycle_length: int = 10) -> List[List[str]]:
        """Detect circular money flows (A->B->C->A)."""
        G = self._graph or self._build_transaction_graph()
        
        if G.number_of_nodes() < 3:
            return []
            
        cycles = []
        try:
            for cycle in nx.simple_cycles(G):
                if len(cycle) <= max_cycle_length and len(cycle) >= 2:
                    cycles.append(cycle)
        except Exception as e:
            logger.warning("Cycle detection error: %s", e)
            
        return cycles[:50]  # Limit output
        
    def detect_fraud_rings(self, min_community_size: int = 3) -> List[List[str]]:
        """Detect potential fraud rings using community detection."""
        G = self._graph or self._build_transaction_graph()
        
        if G.number_of_nodes() < min_community_size:
            return []
            
        # Convert to undirected for community detection
        U = G.to_undirected() if G.is_directed() else G.copy()
        
        try:
            from networkx.algorithms import community
            communities = list(community.greedy_modularity_communities(U))
            suspicious = [
                list(c) for c in communities
                if len(c) >= min_community_size and len(c) <= 50
            ]
            self._communities = {i: list(c) for i, c in enumerate(communities)}
            return suspicious[:20]
        except Exception as e:
            logger.warning("Community detection failed: %s", e)
            return []
            
    def detect_high_centrality_suspects(self, top_n: int = 20) -> List[Tuple[str, float]]:
        """Identify high-betweenness nodes (potential coordinators)."""
        G = self._graph or self._build_transaction_graph()
        
        if G.number_of_nodes() < 2:
            return []
            
        try:
            centrality = nx.betweenness_centrality(G, k=min(100, G.number_of_nodes()))
            sorted_nodes = sorted(
                centrality.items(),
                key=lambda x: x[1],
                reverse=True
            )
            return sorted_nodes[:top_n]
        except Exception as e:
            logger.warning("Centrality analysis failed: %s", e)
            return []
            
    def detect_coordinated_withdrawals(
        self,
        time_window_hours: float = 24,
        min_count: int = 5,
    ) -> List[Dict[str, Any]]:
        """Detect many withdrawals in short time (coordinated)."""
        schema = get_schema_intelligence()
        results = []
        
        for table in schema.get_transaction_tables():
            cols = [c["name"] for c in schema["columns"].get(table, [])]
            amount_col = next((c for c in cols if "amount" in c.lower()), None)
            date_col = next((c for c in cols if "date" in c or "created" in c), None)
            member_col = next((c for c in cols if "member" in c.lower()), None)
            
            if not amount_col or not date_col:
                continue
                
            try:
                with get_db_engine().session() as sess:
                    query = text(f"""
                        SELECT DATE(`{date_col}`) as d, HOUR(`{date_col}`) as h,
                               COUNT(*) as cnt, SUM(CAST(`{amount_col}` AS DECIMAL(20,2))) as total
                        FROM `{table}`
                        WHERE `{amount_col}` < 0 OR `{amount_col}` IS NOT NULL
                        GROUP BY d, h
                        HAVING cnt >= {min_count}
                        ORDER BY cnt DESC
                        LIMIT 20
                    """)
                    rows = sess.execute(query).fetchall()
                    
                for row in rows:
                    results.append({
                        "date": str(row[0]),
                        "hour": int(row[1]),
                        "withdrawal_count": row[2],
                        "total_amount": float(row[3]) if row[3] else 0,
                        "table": table,
                    })
            except Exception as e:
                logger.debug("Coordinated withdrawal check %s: %s", table, e)
                
        return results
        
    def compute_fraud_risk_scores(self) -> Dict[str, FraudRiskScore]:
        """Compute fraud risk scores from graph metrics."""
        G = self._graph or self._build_transaction_graph()
        scores: Dict[str, FraudRiskScore] = {}
        
        if G.number_of_nodes() == 0:
            return scores
            
        # Circular flow involvement
        cycles = self.detect_circular_flows()
        cycle_members: Dict[str, float] = {}
        for cycle in cycles:
            for node in cycle:
                cycle_members[node] = cycle_members.get(node, 0) + 0.3
                
        # Centrality
        try:
            centrality = nx.betweenness_centrality(G, k=min(200, G.number_of_nodes()))
        except Exception:
            centrality = {}
            
        # Community size (large = more suspicious if dense)
        community_size: Dict[str, int] = {}
        if self._communities:
            for members in self._communities.values():
                size = len(members)
                for m in members:
                    community_size[m] = max(community_size.get(m, 0), size)
                    
        for node in G.nodes():
            reasons = []
            risk = 0.0
            
            if node in cycle_members:
                risk += min(0.5, cycle_members[node])
                reasons.append("Involved in circular money flow")
                
            cent = centrality.get(node, 0)
            if cent > 0.1:
                risk += min(0.3, cent * 2)
                reasons.append("High network centrality (potential coordinator)")
                
            comm_sz = community_size.get(node, 0)
            if comm_sz >= 5:
                risk += min(0.2, comm_sz * 0.02)
                reasons.append(f"Member of large cluster (size {comm_sz})")
                
            risk = min(1.0, risk)
            entity_type = "member" if "member" in str(node) or node.startswith("m_") else "account"
            entity_id = node.replace("member_", "").replace("m_", "").replace("account_", "")
            
            scores[node] = FraudRiskScore(
                entity_type=entity_type,
                entity_id=entity_id,
                score=round(risk, 3),
                reasons=reasons,
                related_entities=[],
            )
            
        self._risk_scores = {k: v.score for k, v in scores.items()}
        return scores
        
    def get_risk_scores(self) -> Dict[str, float]:
        """Get cached fraud risk scores."""
        if not self._risk_scores:
            self.compute_fraud_risk_scores()
        return self._risk_scores
        
    def run_full_analysis(self) -> Dict[str, Any]:
        """Run complete graph-based fraud analysis."""
        G = self._build_transaction_graph()
        if G.number_of_nodes() == 0:
            G = self._build_member_transfer_graph()
            
        cycles = self.detect_circular_flows()
        rings = self.detect_fraud_rings()
        centrality = self.detect_high_centrality_suspects()
        coordinated = self.detect_coordinated_withdrawals()
        scores = self.compute_fraud_risk_scores()
        
        high_risk = [(k, v) for k, v in scores.items() if v.score >= 0.5]
        
        return {
            "graph_stats": {
                "nodes": G.number_of_nodes(),
                "edges": G.number_of_edges(),
            },
            "circular_flows_detected": len(cycles),
            "circular_flows_sample": cycles[:5],
            "fraud_rings_detected": len(rings),
            "fraud_rings_sample": rings[:3],
            "high_centrality_suspects": centrality[:10],
            "coordinated_withdrawals": coordinated[:10],
            "high_risk_entities": [
                {"entity": k, "score": v.score, "reasons": v.reasons}
                for k, v in high_risk[:20]
            ],
            "risk_scores": {k: v.score for k, v in list(scores.items())[:50]},
        }


_fraud_graph: Optional[FraudGraphEngine] = None


def get_fraud_graph_engine() -> FraudGraphEngine:
    """Get the fraud graph engine singleton."""
    global _fraud_graph
    if _fraud_graph is None:
        _fraud_graph = FraudGraphEngine()
    return _fraud_graph
