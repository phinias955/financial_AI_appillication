"""
Autonomous Accounting Audit Engine - Detects accounting inconsistencies,
debit/credit imbalances, duplicate transactions, and ledger anomalies.
"""
import logging
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional

import pandas as pd
from sqlalchemy import text

from database_engine import get_db_engine
from schema_intelligence import get_schema_intelligence

logger = logging.getLogger(__name__)


class RiskSeverity(str, Enum):
    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    INFO = "info"


@dataclass
class AuditFinding:
    """Single audit finding with risk and context."""
    finding_type: str
    description: str
    severity: RiskSeverity
    affected_entities: List[str]
    suggested_explanation: Optional[str] = None
    raw_data: Optional[Dict] = None
    timestamp: str = field(default_factory=lambda: datetime.utcnow().isoformat())


class AuditEngine:
    """
    Autonomous accounting audit engine.
    Performs automated financial audits and generates AI audit reports.
    """
    
    def __init__(self):
        self._findings: List[AuditFinding] = []
        
    def _add_finding(
        self,
        finding_type: str,
        description: str,
        severity: RiskSeverity,
        affected: List[str],
        explanation: Optional[str] = None,
        raw: Optional[Dict] = None,
    ) -> None:
        self._findings.append(AuditFinding(
            finding_type=finding_type,
            description=description,
            severity=severity,
            affected_entities=affected,
            suggested_explanation=explanation,
            raw_data=raw,
        ))
        
    def _discover_ledger_tables(self) -> List[Dict[str, str]]:
        """Discover tables with debit/credit structure."""
        schema = get_schema_intelligence().discover_schema()
        candidates = []
        
        for table in schema["tables"]:
            cols = [c["name"].lower() for c in schema["columns"].get(table, [])]
            has_debit = any("debit" in c or "dr" == c for c in cols)
            has_credit = any("credit" in c or "cr" == c for c in cols)
            has_amount = any("amount" in c for c in cols)
            
            if (has_debit and has_credit) or (has_amount and ("debit" in str(cols) or "credit" in str(cols))):
                candidates.append({
                    "table": table,
                    "debit_col": next((c for c in cols if "debit" in c or c == "dr"), None)
                    or next((c for c in cols if "amount" in c), None),
                    "credit_col": next((c for c in cols if "credit" in c or c == "cr"), None)
                    or next((c for c in cols if "amount" in c and c != "debit"), None),
                    "amount_col": next((c for c in cols if "amount" in c), None),
                    "account_col": next((c for c in cols if "account" in c or "ledger" in c), None)
                    or "id",
                })
                
        return candidates
        
    def _discover_transaction_tables(self) -> List[Dict[str, str]]:
        """Discover transaction tables with amounts."""
        schema = get_schema_intelligence().discover_schema()
        candidates = []
        
        for table in schema["tables"]:
            cols = [c["name"].lower() for c in schema["columns"].get(table, [])]
            amount_cols = [c for c in cols if "amount" in c or "balance" in c or "debit" in c or "credit" in c]
            date_cols = [c for c in cols if "date" in c or "created" in c]
            
            if amount_cols and (date_cols or "id" in cols):
                candidates.append({
                    "table": table,
                    "amount_col": amount_cols[0] if amount_cols else cols[0],
                    "date_col": date_cols[0] if date_cols else None,
                    "id_col": "id" if "id" in cols else cols[0],
                })
                
        return candidates
        
    def check_debit_credit_imbalance(self) -> List[AuditFinding]:
        """Detect debit/credit imbalances in ledger tables."""
        findings = []
        tables = self._discover_ledger_tables()
        
        for t in tables:
            debit_col = t.get("debit_col")
            credit_col = t.get("credit_col")
            if not debit_col or not credit_col:
                continue
                
            try:
                with get_db_engine().session() as sess:
                    query = text(f"""
                        SELECT 
                            SUM(CAST(`{debit_col}` AS DECIMAL(20,2))) as total_debit,
                            SUM(CAST(`{credit_col}` AS DECIMAL(20,2))) as total_credit,
                            COUNT(*) as entry_count
                        FROM `{t['table']}`
                        WHERE `{debit_col}` IS NOT NULL AND `{credit_col}` IS NOT NULL
                    """)
                    result = sess.execute(query).fetchone()
                    
                if result:
                    total_debit = float(result[0] or 0)
                    total_credit = float(result[1] or 0)
                    diff = abs(total_debit - total_credit)
                    
                    if diff > 0.01:  # Tolerance for float
                        severity = RiskSeverity.CRITICAL if diff > 1000 else RiskSeverity.HIGH
                        self._add_finding(
                            finding_type="debit_credit_imbalance",
                            description=f"Ledger imbalance in {t['table']}: Debit={total_debit:.2f}, Credit={total_credit:.2f}, Difference={diff:.2f}",
                            severity=severity,
                            affected=[t["table"]],
                            explanation="Possible double-entry error, missing entry, or reversal. Verify all journal entries balance.",
                            raw={"total_debit": total_debit, "total_credit": total_credit, "difference": diff},
                        )
            except Exception as e:
                logger.warning("Debit/credit check failed for %s: %s", t["table"], e)
                
        return self._findings[-len(findings):] if findings else []
        
    def check_duplicate_transactions(self) -> List[AuditFinding]:
        """Detect duplicate transactions."""
        tables = self._discover_transaction_tables()
        
        for t in tables:
            amount_col = t["amount_col"]
            id_col = t["id_col"]
            
            try:
                with get_db_engine().session() as sess:
                    query = text(f"""
                        SELECT `{amount_col}` as amt, COUNT(*) as cnt
                        FROM `{t['table']}`
                        WHERE `{amount_col}` IS NOT NULL
                        GROUP BY `{amount_col}`
                        HAVING COUNT(*) > 1
                        LIMIT 100
                    """)
                    dupes = sess.execute(query).fetchall()
                    
                for row in dupes:
                    if row[1] > 1:
                        self._add_finding(
                            finding_type="duplicate_transaction",
                            description=f"Duplicate transactions in {t['table']}: amount={row[0]}, count={row[1]}",
                            severity=RiskSeverity.HIGH if row[1] > 3 else RiskSeverity.MEDIUM,
                            affected=[t["table"]],
                            explanation="Possible duplicate posting or data entry error. Review for reversals.",
                            raw={"amount": float(row[0]) if row[0] else 0, "duplicate_count": row[1]},
                        )
            except Exception as e:
                logger.warning("Duplicate check failed for %s: %s", t["table"], e)
                
        return self._findings
        
    def check_negative_balances(self) -> List[AuditFinding]:
        """Detect negative balances where they should not exist."""
        schema = get_schema_intelligence().discover_schema()
        
        for table in schema["tables"]:
            amount_cols = get_schema_intelligence().get_amount_columns(table)
            balance_cols = [c for c in amount_cols if "balance" in c.lower()]
            
            for col in balance_cols or amount_cols[:1]:
                if not col:
                    continue
                try:
                    with get_db_engine().session() as sess:
                        query = text(f"""
                            SELECT COUNT(*) as cnt, MIN(`{col}`) as min_val
                            FROM `{table}`
                            WHERE `{col}` < 0
                        """)
                        result = sess.execute(query).fetchone()
                        
                    if result and result[0] and result[0] > 0:
                        self._add_finding(
                            finding_type="negative_balance",
                            description=f"Negative balances in {table}.{col}: {result[0]} records, min={result[1]}",
                            severity=RiskSeverity.HIGH if result[0] > 10 else RiskSeverity.MEDIUM,
                            affected=[f"{table}.{col}"],
                            explanation="Savings or share accounts may not permit negative balances. Verify overdraft policy.",
                            raw={"count": result[0], "min_balance": float(result[1]) if result[1] else 0},
                        )
                except Exception as e:
                    logger.debug("Negative balance check %s.%s: %s", table, col, e)
                    
        return self._findings
        
    def check_missing_journal_entries(self) -> List[AuditFinding]:
        """Check for orphaned or incomplete journal entries."""
        schema = get_schema_intelligence().discover_schema()
        fks = schema.get("foreign_keys", [])
        
        for fk in fks:
            ref_table = fk.get("referred_table")
            if not ref_table or ref_table not in schema["tables"]:
                continue
                
            table = fk["table"]
            cols = fk.get("constrained_columns", [])
            ref_cols = fk.get("referred_columns", [])
            
            if not cols or not ref_cols:
                continue
                
            try:
                with get_db_engine().session() as sess:
                    join_cond = " AND ".join(
                        f"a.`{c}` = b.`{r}`" for c, r in zip(cols, ref_cols)
                    )
                    query = text(f"""
                        SELECT COUNT(*) FROM `{table}` a
                        LEFT JOIN `{ref_table}` b ON {join_cond}
                        WHERE b.`{ref_cols[0]}` IS NULL
                    """)
                    orphan_count = sess.execute(query).scalar()
                    
                if orphan_count and orphan_count > 0:
                    self._add_finding(
                        finding_type="missing_reference",
                        description=f"Orphaned records in {table}: {orphan_count} entries reference non-existent {ref_table}",
                        severity=RiskSeverity.MEDIUM,
                        affected=[table, ref_table],
                        explanation="Foreign key references may be broken. Data may have been deleted without cascade.",
                        raw={"orphan_count": orphan_count, "referenced_table": ref_table},
                    )
            except Exception as e:
                logger.debug("Orphan check %s -> %s: %s", table, ref_table, e)
                
        return self._findings
        
    def check_abnormal_interest(self) -> List[AuditFinding]:
        """Detect abnormal interest calculations if interest fields exist."""
        schema = get_schema_intelligence().discover_schema()
        
        for table in schema["tables"]:
            cols = [c["name"].lower() for c in schema["columns"].get(table, [])]
            interest_cols = [c for c in cols if "interest" in c]
            
            for col in interest_cols:
                try:
                    with get_db_engine().session() as sess:
                        query = text(f"""
                            SELECT AVG(`{col}`) as avg_val, STDDEV(`{col}`) as std_val,
                                   MAX(`{col}`) as max_val, MIN(`{col}`) as min_val
                            FROM `{table}`
                            WHERE `{col}` IS NOT NULL AND `{col}` > 0
                        """)
                        result = sess.execute(query).fetchone()
                        
                    if result and result[1] and result[1] > 0:
                        avg, std, max_v, min_v = result[0], result[1], result[2], result[3]
                        # Flag if max interest > avg + 5 std (extreme outlier)
                        if max_v and avg and std and (max_v - avg) / std > 5:
                            self._add_finding(
                                finding_type="abnormal_interest",
                                description=f"Extreme interest value in {table}.{col}: max={max_v}, avg={avg}",
                                severity=RiskSeverity.MEDIUM,
                                affected=[f"{table}.{col}"],
                                explanation="Interest calculation may be incorrect for some records.",
                                raw={"max": float(max_v), "avg": float(avg), "std": float(std)},
                            )
                except Exception as e:
                    logger.debug("Interest check %s.%s: %s", table, col, e)
                    
        return self._findings
        
    def run_full_audit(self) -> Dict[str, Any]:
        """Execute complete autonomous audit and generate report."""
        self._findings.clear()
        
        self.check_debit_credit_imbalance()
        self.check_duplicate_transactions()
        self.check_negative_balances()
        self.check_missing_journal_entries()
        self.check_abnormal_interest()
        
        by_severity = {}
        for f in self._findings:
            by_severity.setdefault(f.severity.value, []).append({
                "finding_type": f.finding_type,
                "description": f.description,
                "affected_entities": f.affected_entities,
                "suggested_explanation": f.suggested_explanation,
                "timestamp": f.timestamp,
            })
            
        report = {
            "audit_timestamp": datetime.utcnow().isoformat(),
            "total_findings": len(self._findings),
            "findings_by_severity": by_severity,
            "findings": [
                {
                    "finding_type": f.finding_type,
                    "description": f.description,
                    "severity": f.severity.value,
                    "affected_entities": f.affected_entities,
                    "suggested_explanation": f.suggested_explanation,
                    "timestamp": f.timestamp,
                }
                for f in self._findings
            ],
            "summary": {
                "critical": len([f for f in self._findings if f.severity == RiskSeverity.CRITICAL]),
                "high": len([f for f in self._findings if f.severity == RiskSeverity.HIGH]),
                "medium": len([f for f in self._findings if f.severity == RiskSeverity.MEDIUM]),
                "low": len([f for f in self._findings if f.severity == RiskSeverity.LOW]),
            },
        }
        
        return report


_audit_engine: Optional[AuditEngine] = None


def get_audit_engine() -> AuditEngine:
    """Get the audit engine singleton."""
    global _audit_engine
    if _audit_engine is None:
        _audit_engine = AuditEngine()
    return _audit_engine
