"""
LLM Financial Reasoning Agent - Natural language financial queries
with database access and reasoning capabilities.
"""
import json
import logging
from typing import Any, Dict, List, Optional

from config import get_settings

logger = logging.getLogger(__name__)


class LLMFinancialAgent:
    """
    Reasoning agent for natural language financial queries.
    Uses LLM orchestration to interpret queries, retrieve data, and produce structured responses.
    """
    
    def __init__(self):
        self._tools: Dict[str, callable] = {}
        self._llm = None
        self._chain = None
        self._setup_tools()
        
    def _setup_tools(self) -> None:
        """Register tools the agent can use for financial analysis."""
        from audit_engine import get_audit_engine
        from fraud_graph_engine import get_fraud_graph_engine
        from fraud_ml_engine import get_fraud_ml_engine
        from risk_scoring_engine import get_risk_scoring_engine
        
        self._tools["get_audit_report"] = lambda: get_audit_engine().run_full_audit()
        self._tools["get_fraud_detection"] = lambda: get_fraud_graph_engine().run_full_analysis()
        self._tools["get_anomalies"] = lambda: get_fraud_ml_engine().run_full_analysis()
        self._tools["get_risk_scores"] = lambda: get_risk_scoring_engine().get_all_risk_scores()
        self._tools["get_financial_health"] = lambda: {
            "sacco_stability_score": get_risk_scoring_engine().compute_sacco_stability_score(),
        }
        
    def _get_llm_chain(self):
        """Lazily initialize LLM chain if API key is available."""
        if self._chain is not None:
            return self._chain
            
        settings = get_settings()
        if not settings.openai_api_key:
            logger.warning("OPENAI_API_KEY not set - LLM agent running in fallback mode")
            return None
            
        try:
            from audit_engine import get_audit_engine
            from fraud_graph_engine import get_fraud_graph_engine
            from fraud_ml_engine import get_fraud_ml_engine
            from risk_scoring_engine import get_risk_scoring_engine

            from langchain_openai import ChatOpenAI
            from langchain.agents import AgentExecutor, create_tool_calling_agent
            from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
            from langchain_core.tools import tool

            llm = ChatOpenAI(
                model=settings.llm_model,
                temperature=settings.llm_temperature,
                api_key=settings.openai_api_key,
            )

            @tool
            def get_audit_report() -> str:
                """Get the latest autonomous accounting audit report with findings and severity."""
                return json.dumps(get_audit_engine().run_full_audit(), default=str)

            @tool
            def get_fraud_detection() -> str:
                """Get graph-based fraud detection results: circular flows, fraud rings, risk scores."""
                return json.dumps(get_fraud_graph_engine().run_full_analysis(), default=str)

            @tool
            def get_anomalies() -> str:
                """Get ML-detected anomalies and high-risk transactions."""
                return json.dumps(get_fraud_ml_engine().run_full_analysis(), default=str)

            @tool
            def get_risk_scores() -> str:
                """Get financial risk scores for members, transactions, and SACCO stability."""
                return json.dumps(get_risk_scoring_engine().get_all_risk_scores(), default=str)

            @tool
            def get_financial_health() -> str:
                """Get overall SACCO financial health/stability score (0-100)."""
                return json.dumps({
                    "sacco_stability_score": get_risk_scoring_engine().compute_sacco_stability_score(),
                })

            tools = [get_audit_report, get_fraud_detection, get_anomalies, get_risk_scores, get_financial_health]
            
            prompt = ChatPromptTemplate.from_messages([
                ("system", """You are a financial intelligence assistant for a SACCO platform.
Answer user questions about audits, fraud, anomalies, and risk using the available tools.
Always use tools to fetch current data before answering. Be concise and factual."""),
                MessagesPlaceholder(variable_name="chat_history", optional=True),
                ("human", "{input}"),
                MessagesPlaceholder(variable_name="agent_scratchpad"),
            ])
            
            agent = create_tool_calling_agent(llm, tools, prompt)
            self._chain = AgentExecutor(agent=agent, tools=tools, verbose=False)
            return self._chain
            
        except ImportError as e:
            logger.warning("LangChain not fully available: %s", e)
            return None
        except Exception as e:
            logger.warning("LLM initialization failed: %s", e)
            return None
            
    def _fallback_response(self, query: str) -> Dict[str, Any]:
        """Produce structured response without LLM using rule-based routing."""
        query_lower = query.lower()
        
        from audit_engine import get_audit_engine
        from fraud_graph_engine import get_fraud_graph_engine
        from fraud_ml_engine import get_fraud_ml_engine
        from risk_scoring_engine import get_risk_scoring_engine
        
        if "suspicious" in query_lower or "fraud" in query_lower:
            data = get_fraud_graph_engine().run_full_analysis()
            return {
                "query": query,
                "interpretation": "Suspicious transactions and fraud detection",
                "data": data,
                "summary": f"Found {len(data.get('high_risk_entities', []))} high-risk entities.",
            }
        elif "audit" in query_lower or "inconsist" in query_lower or "ledger" in query_lower:
            data = get_audit_engine().run_full_audit()
            return {
                "query": query,
                "interpretation": "Accounting audit and consistency check",
                "data": data,
                "summary": f"Audit found {data.get('total_findings', 0)} issues.",
            }
        elif "anomal" in query_lower or "abnormal" in query_lower:
            data = get_fraud_ml_engine().run_full_analysis()
            return {
                "query": query,
                "interpretation": "ML anomaly detection",
                "data": data,
                "summary": f"Detected {data.get('anomalies_detected', 0)} anomalies.",
            }
        elif "risk" in query_lower or "member" in query_lower:
            data = get_risk_scoring_engine().get_all_risk_scores()
            return {
                "query": query,
                "interpretation": "Risk scores and financial health",
                "data": data,
                "summary": f"SACCO stability: {data.get('sacco_stability_score', 'N/A')}/100",
            }
        elif "health" in query_lower or "stability" in query_lower:
            score = get_risk_scoring_engine().compute_sacco_stability_score()
            return {
                "query": query,
                "interpretation": "Financial health",
                "data": {"sacco_stability_score": score},
                "summary": f"SACCO stability score: {score}/100",
            }
        else:
            # General - return risk summary
            data = get_risk_scoring_engine().get_all_risk_scores()
            return {
                "query": query,
                "interpretation": "General financial intelligence",
                "data": data,
                "summary": "Financial risk and health overview.",
            }
            
    def query(self, user_query: str) -> Dict[str, Any]:
        """
        Process natural language financial query and return structured response.
        """
        chain = self._get_llm_chain()
        
        if chain is None:
            return self._fallback_response(user_query)
            
        try:
            result = chain.invoke({"input": user_query})
            return {
                "query": user_query,
                "response": result.get("output", str(result)),
                "interpretation": "LLM-generated response",
                "source": "llm_agent",
            }
        except Exception as e:
            logger.warning("LLM query failed, using fallback: %s", e)
            response = self._fallback_response(user_query)
            response["fallback_used"] = True
            response["fallback_reason"] = str(e)
            return response


_llm_agent: Optional[LLMFinancialAgent] = None


def get_llm_financial_agent() -> LLMFinancialAgent:
    """Get the LLM financial agent singleton."""
    global _llm_agent
    if _llm_agent is None:
        _llm_agent = LLMFinancialAgent()
    return _llm_agent
