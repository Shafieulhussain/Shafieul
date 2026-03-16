"""
summarizer.py
-------------
Uses LangChain + OpenAI to generate plain-English root-cause
summaries from clusters of anomalous log records.
"""

import os
from typing import List

from ingest.log_parser import LogRecord

# ---------------------------------------------------------------------------
# LangChain / OpenAI imports — gracefully degrade if not installed
# ---------------------------------------------------------------------------
try:
    from langchain.chat_models import ChatOpenAI
    from langchain.prompts import ChatPromptTemplate
    from langchain.schema import HumanMessage, SystemMessage
    LANGCHAIN_AVAILABLE = True
except ImportError:
    LANGCHAIN_AVAILABLE = False


SYSTEM_PROMPT = """You are a senior Site Reliability Engineer (SRE) analyzing anomalous 
system logs. Your job is to:
1. Identify the most likely root cause of the anomaly cluster.
2. Summarize what went wrong in plain English (2-3 sentences max).
3. Suggest one immediate remediation action.
Be concise, technical, and direct. Do not repeat the raw log data."""

USER_TEMPLATE = """The following log lines were flagged as anomalous by our ML detection system.
Analyze them and provide a root-cause summary.

ANOMALOUS LOGS:
{log_block}

Respond in this format:
Root Cause: <one sentence>
Impact: <one sentence>  
Suggested Action: <one sentence>"""


def _format_log_block(records: List[LogRecord]) -> str:
    lines = []
    for r in records:
        lines.append(
            f"[{r.timestamp}] {r.level} service={r.service} "
            f"cpu={r.cpu}% mem={r.mem}% latency={r.latency_ms}ms status={r.status}"
        )
    return "\n".join(lines)


def summarize_anomalies(anomalous_records: List[LogRecord]) -> str:
    """
    Generate a plain-English root-cause summary for a list of anomalous records.
    Falls back to a rule-based summary if LangChain/OpenAI is unavailable.
    """
    if not anomalous_records:
        return "No anomalies detected."

    if not LANGCHAIN_AVAILABLE or not os.getenv("OPENAI_API_KEY"):
        return _rule_based_summary(anomalous_records)

    try:
        llm = ChatOpenAI(
            model_name="gpt-3.5-turbo",
            temperature=0.2,
            openai_api_key=os.getenv("OPENAI_API_KEY"),
        )
        prompt = ChatPromptTemplate.from_messages([
            ("system", SYSTEM_PROMPT),
            ("human", USER_TEMPLATE),
        ])
        log_block = _format_log_block(anomalous_records)
        messages = prompt.format_messages(log_block=log_block)
        response = llm(messages)
        return response.content.strip()

    except Exception as e:
        print(f"[LLM Summarizer] OpenAI call failed: {e}. Falling back to rule-based summary.")
        return _rule_based_summary(anomalous_records)


def _rule_based_summary(records: List[LogRecord]) -> str:
    """
    Fallback: generate a deterministic summary from feature statistics.
    Used when OpenAI API key is not set or LangChain is unavailable.
    """
    services = list({r.service for r in records})
    avg_cpu = sum(r.cpu for r in records) / len(records)
    avg_latency = sum(r.latency_ms for r in records) / len(records)
    error_count = sum(1 for r in records if r.status >= 500)
    levels = [r.level for r in records]

    issues = []
    if avg_cpu > 60:
        issues.append(f"high CPU utilization (avg {avg_cpu:.1f}%)")
    if avg_latency > 500:
        issues.append(f"elevated latency (avg {avg_latency:.0f}ms)")
    if error_count > 0:
        issues.append(f"{error_count} HTTP 5xx error(s)")

    issue_str = ", ".join(issues) if issues else "unusual metric patterns"
    service_str = ", ".join(services)

    return (
        f"Root Cause: Anomalous activity detected in [{service_str}] "
        f"characterized by {issue_str}.\n"
        f"Impact: {len(records)} log entries flagged; service degradation likely during this window.\n"
        f"Suggested Action: Check recent deployments and resource limits for [{service_str}]; "
        f"consider scaling or rolling back if errors persist."
    )
