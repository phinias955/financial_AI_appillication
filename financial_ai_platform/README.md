# Financial AI Platform

**Bank-Grade Financial Intelligence and Fraud Detection** for SACCO (Savings and Credit Cooperative) platforms. This system operates as an independent analytics layer that connects to your database in **read-only mode**—the core SACCO platform remains unchanged.

## Features

- **Autonomous Financial Auditing** – Debit/credit imbalances, duplicates, negative balances, missing entries
- **Graph-Based Fraud Detection** – Circular flows, fraud rings, coordinated withdrawals, community detection
- **ML Anomaly Detection** – Isolation Forest, DBSCAN, unsupervised learning
- **Continuous Learning** – Scheduled model retraining, adaptive thresholds
- **LLM Financial Reasoning** – Natural language queries (e.g., "Show suspicious transactions this week")
- **Risk Scoring** – Transaction, member, account, and SACCO stability scores
- **Secure REST API** – Token authentication, audit logging

## Architecture

```
financial_ai_platform/
├── main.py                 # FastAPI app entry point
├── config.py               # Configuration (env vars)
├── database_engine.py      # Read-only DB connection
├── schema_intelligence.py  # Schema discovery, FK detection
├── data_profiler.py       # Statistical profiling, baselines
├── audit_engine.py        # Autonomous accounting audit
├── fraud_graph_engine.py  # Graph-based fraud detection
├── fraud_ml_engine.py     # ML anomaly detection
├── risk_scoring_engine.py # Unified risk scores
├── learning_engine.py     # Scheduled retraining
├── llm_financial_agent.py # Natural language query agent
├── api_routes.py          # REST API endpoints
├── requirements.txt
├── .env.example
└── README.md
```

## Installation

### 1. Create virtual environment

```bash
cd financial_ai_platform
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or: venv\Scripts\activate  # Windows
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```
 
### 3. Configure environment

```bash
cp .env.example .env
# Edit .env with your database credentials
```

Example `.env`:

```
DB_HOST=localhost
DB_PORT=3306
DB_NAME=tudarco_sacco
DB_USER=root
DB_PASS=your_password
DB_CHARSET=utf8mb4
DB_READONLY=true

API_SECRET_KEY=your-secret-key-change-in-production

# Optional: for natural language queries
OPENAI_API_KEY=sk-...
LLM_MODEL=gpt-4
```

### 4. Create data directories

```bash
mkdir -p data/models data/profiles
```

### 5. Run the API server

```bash
python main.py
# or: uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

API docs: http://localhost:8000/docs

## Database Configuration

The platform connects to MySQL in **read-only** mode. Ensure the database user has `SELECT` privileges only:

```sql
CREATE USER 'ai_reader'@'localhost' IDENTIFIED BY 'secure_password';
GRANT SELECT ON tudarco_sacco.* TO 'ai_reader'@'localhost';
FLUSH PRIVILEGES;
```

The AI **auto-discovers** tables and schema—no manual configuration required. It identifies:

- Transaction tables (amount, date, member columns)
- Member tables
- Ledger tables (debit/credit)
- Foreign key relationships

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/ai/audit-report` | GET | Autonomous accounting audit report |
| `/ai/fraud-detection` | GET | Graph-based fraud analysis |
| `/ai/anomalies` | GET | ML-detected anomalies |
| `/ai/risk-scores` | GET | Transaction/member/account risk scores |
| `/ai/financial-health` | GET | SACCO stability score (0–100) |
| `/ai/query` | POST | Natural language financial query |
| `/ai/schema` | GET | Discovered database schema |
| `/ai/profiles` | GET | Data profiling results |
| `/ai/token` | POST | Create API token |

### Example API Usage

**Get audit report:**
```bash
curl http://localhost:8000/ai/audit-report
```

**Get fraud detection:**
```bash
curl http://localhost:8000/ai/fraud-detection
```

**Natural language query:**
```bash
curl -X POST http://localhost:8000/ai/query \
  -H "Content-Type: application/json" \
  -d '{"query": "Which members have high fraud risk?"}'
```

**With authentication:**
```bash
TOKEN=$(curl -X POST "http://localhost:8000/ai/token?subject=admin" | jq -r .access_token)
curl -H "Authorization: Bearer $TOKEN" http://localhost:8000/ai/audit-report
```

## Example Outputs

### Audit Report

```json
{
  "audit_timestamp": "2025-03-02T12:00:00",
  "total_findings": 3,
  "findings_by_severity": {
    "high": [{
      "finding_type": "duplicate_transaction",
      "description": "Duplicate transactions in transactions: amount=5000, count=3",
      "affected_entities": ["transactions"],
      "suggested_explanation": "Possible duplicate posting. Review for reversals."
    }]
  },
  "summary": {"critical": 0, "high": 1, "medium": 2, "low": 0}
}
```

### Fraud Detection

```json
{
  "graph_stats": {"nodes": 150, "edges": 320},
  "circular_flows_detected": 2,
  "fraud_rings_detected": 1,
  "high_risk_entities": [
    {"entity": "member_42", "score": 0.76, "reasons": ["Involved in circular money flow"]}
  ]
}
```

### Financial Health

```json
{
  "sacco_stability_score": 84,
  "timestamp": "2025-03-02T12:00:00"
}
```

## Security & Governance

- **Read-only database** – No writes to the SACCO database
- **Token authentication** – JWT-based API auth
- **Activity logging** – All analysis activity logged
- **Audit trail** – AI decisions and findings recorded

## License

MIT
