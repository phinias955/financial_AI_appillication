# Financial AI Platform - API Examples

## Quick Start

```bash
# Start the server
cd financial_ai_platform && python main.py

# Server runs at http://localhost:8000
# Swagger docs: http://localhost:8000/docs
```

## Endpoint Examples

### 1. Audit Report

Detects debit/credit imbalances, duplicates, negative balances, missing references.

```bash
curl http://localhost:8000/ai/audit-report | jq .
```

**Sample response:**
```json
{
  "audit_timestamp": "2025-03-02T14:30:00",
  "total_findings": 2,
  "findings": [
    {
      "finding_type": "duplicate_transaction",
      "description": "Duplicate transactions in transactions: amount=10000, count=2",
      "severity": "medium",
      "affected_entities": ["transactions"],
      "suggested_explanation": "Possible duplicate posting or data entry error."
    }
  ],
  "summary": {"critical": 0, "high": 0, "medium": 1, "low": 1}
}
```

### 2. Fraud Detection

Graph-based analysis: circular flows, fraud rings, high-centrality nodes.

```bash
curl http://localhost:8000/ai/fraud-detection | jq .
```

**Sample response:**
```json
{
  "graph_stats": {"nodes": 85, "edges": 120},
  "circular_flows_detected": 1,
  "circular_flows_sample": [["member_5", "member_12", "member_5"]],
  "fraud_rings_detected": 0,
  "high_risk_entities": [
    {
      "entity": "member_12",
      "score": 0.62,
      "reasons": ["Involved in circular money flow", "High network centrality"]
    }
  ]
}
```

### 3. Anomalies (ML)

Isolation Forest + DBSCAN anomaly detection.

```bash
curl http://localhost:8000/ai/anomalies | jq .
```

### 4. Risk Scores

Transaction, member, and SACCO-level risk scores.

```bash
curl http://localhost:8000/ai/risk-scores | jq .
```

### 5. Financial Health

SACCO stability score (0-100).

```bash
curl http://localhost:8000/ai/financial-health | jq .
```

**Sample response:**
```json
{
  "sacco_stability_score": 87.5,
  "timestamp": "2025-03-02T14:30:00"
}
```

### 6. Natural Language Query

```bash
curl -X POST http://localhost:8000/ai/query \
  -H "Content-Type: application/json" \
  -d '{"query": "Show suspicious transactions this week"}' | jq .
```

**Example queries:**
- "Which members have high fraud risk?"
- "Are there accounting inconsistencies in the ledger?"
- "Explain abnormal financial patterns detected today."

### 7. Authentication

```bash
# Get token
TOKEN=$(curl -s -X POST "http://localhost:8000/ai/token?subject=admin" | jq -r .access_token)

# Use token
curl -H "Authorization: Bearer $TOKEN" http://localhost:8000/ai/audit-report | jq .
```
