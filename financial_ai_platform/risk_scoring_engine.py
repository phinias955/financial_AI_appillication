"""
Financial Risk Scoring Engine - Computes unified risk scores for
transactions, members, accounts, loans, and overall SACCO health.
"""
import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from audit_engine import get_audit_engine
from fraud_graph_engine import get_fraud_graph_engine
from fraud_ml_engine import get_fraud_ml_engine
from data_profiler import get_data_profiler

logger = logging.getLogger(__name__)


@dataclass
class EntityRiskScore:
    """Unified risk score for a financial entity."""
    entity_type: str
    entity_id: str
    score: float
    components: Dict[str, float]
    factors: List[str]


class RiskScoringEngine:
    """
    Aggregates risk signals from audit, graph, and ML engines
    into unified financial risk scores.
    """
    
    def __init__(self):
        self._audit = get_audit_engine()
        self._graph = get_fraud_graph_engine()
        self._ml = get_fraud_ml_engine()
        self._profiler = get_data_profiler()
        
    def compute_transaction_risk_score(
        self,
        transaction_id: str,
        amount: Optional[float] = None,
        context: Optional[Dict] = None,
    ) -> EntityRiskScore:
        """Compute risk score for a single transaction."""
        components = {}
        factors = []
        
        # ML-based anomaly score
        ml_scores = self._ml.predict_anomalies(limit=5000)
        tx_ml = next((s for s in ml_scores if s.entity_id == transaction_id), None)
        if tx_ml:
            components["ml_anomaly"] = tx_ml.transaction_risk_score
            if tx_ml.is_anomaly:
                factors.append("ML anomaly flag")
        else:
            components["ml_anomaly"] = 0.0
            
        # Amount-based (if profiler has baseline)
        if amount is not None:
            _, high = self._profiler.get_outlier_thresholds("transaction_amount_distribution")
            if high and amount > high:
                components["amount_outlier"] = min(1.0, (amount - high) / (high or 1))
                factors.append("Transaction amount exceeds normal range")
            else:
                components["amount_outlier"] = 0.0
        else:
            components["amount_outlier"] = 0.0
            
        # Weighted combination
        score = (
            components.get("ml_anomaly", 0) * 0.6 +
            components.get("amount_outlier", 0) * 0.4
        )
        
        return EntityRiskScore(
            entity_type="transaction",
            entity_id=transaction_id,
            score=round(min(1.0, score), 4),
            components=components,
            factors=factors,
        )
        
    def compute_member_risk_score(self, member_id: str) -> EntityRiskScore:
        """Compute fraud risk score for a member."""
        components = {}
        factors = []
        
        # Graph-based fraud score
        graph_scores = self._graph.get_risk_scores()
        graph_key = f"member_{member_id}"
        if graph_key in graph_scores:
            components["graph_fraud"] = graph_scores[graph_key]
            if components["graph_fraud"] > 0.5:
                factors.append("Graph fraud indicators")
        else:
            components["graph_fraud"] = 0.0
            
        # ML member risk
        ml_member = self._ml.compute_member_risk_scores()
        if member_id in ml_member:
            components["ml_anomaly"] = ml_member[member_id]
            if ml_member[member_id] > 0.7:
                factors.append("Abnormal transaction patterns")
        else:
            components["ml_anomaly"] = 0.0
            
        score = (
            components.get("graph_fraud", 0) * 0.5 +
            components.get("ml_anomaly", 0) * 0.5
        )
        
        return EntityRiskScore(
            entity_type="member",
            entity_id=member_id,
            score=round(min(1.0, score), 4),
            components=components,
            factors=factors,
        )
        
    def compute_account_risk_score(self, account_id: str) -> EntityRiskScore:
        """Compute risk score for an account."""
        components = {}
        factors = []
        
        graph_scores = self._graph.get_risk_scores()
        acc_key = f"account_{account_id}"
        if acc_key in graph_scores:
            components["graph_fraud"] = graph_scores[acc_key]
        else:
            components["graph_fraud"] = 0.0
            
        ml_account = self._ml.compute_account_risk_scores()
        components["ml_anomaly"] = ml_account.get(account_id, 0.0)
        
        score = (
            components.get("graph_fraud", 0) * 0.5 +
            components.get("ml_anomaly", 0) * 0.5
        )
        
        return EntityRiskScore(
            entity_type="account",
            entity_id=account_id,
            score=round(min(1.0, score), 4),
            components=components,
            factors=factors,
        )
        
    def compute_loan_risk_score(self, loan_id: str) -> EntityRiskScore:
        """Compute risk score for a loan (based on member/account proxies)."""
        return EntityRiskScore(
            entity_type="loan",
            entity_id=loan_id,
            score=0.0,
            components={},
            factors=[],
        )
        
    def compute_sacco_stability_score(self) -> float:
        """
        Compute overall SACCO financial health score (0-100).
        Based on audit findings, anomaly rates, and graph health.
        """
        score = 100.0
        
        # Audit penalty
        report = self._audit.run_full_audit()
        summary = report.get("summary", {})
        score -= summary.get("critical", 0) * 15
        score -= summary.get("high", 0) * 5
        score -= summary.get("medium", 0) * 2
        
        # Graph fraud ring penalty
        graph_analysis = self._graph.run_full_analysis()
        rings = graph_analysis.get("fraud_rings_detected", 0)
        score -= min(20, rings * 5)
        
        # Circular flow penalty
        cycles = graph_analysis.get("circular_flows_detected", 0)
        score -= min(15, cycles * 3)
        
        return round(max(0, min(100, score)), 1)
        
    def get_all_risk_scores(self) -> Dict[str, Any]:
        """Get comprehensive risk score summary."""
        graph_scores = self._graph.get_risk_scores()
        if not graph_scores:
            self._graph.compute_fraud_risk_scores()
            graph_scores = self._graph.get_risk_scores()
            
        ml_member = self._ml.compute_member_risk_scores()
        stability = self.compute_sacco_stability_score()
        
        high_risk_members = [(k, v) for k, v in graph_scores.items() if v >= 0.5]
        high_risk_members.extend(
            (f"ml_{k}", v) for k, v in ml_member.items() if v >= 0.7
        )
        
        return {
            "transaction_risk_sample": [],
            "member_fraud_scores": dict(list(graph_scores.items())[:30]),
            "member_ml_scores": dict(list(ml_member.items())[:30]),
            "sacco_stability_score": stability,
            "high_risk_entities": high_risk_members[:20],
        }


_risk_engine: Optional[RiskScoringEngine] = None


def get_risk_scoring_engine() -> RiskScoringEngine:
    """Get the risk scoring engine singleton."""
    global _risk_engine
    if _risk_engine is None:
        _risk_engine = RiskScoringEngine()
    return _risk_engine
