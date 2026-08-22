"""
Business Operations AI Agent
===============================
A real tool-calling agent (not just RAG) built with LangGraph. Given a
natural-language business question, the agent decides -- on its own,
via LLM reasoning -- whether it needs to:
  (a) query the warehouse for historical data,
  (b) call the forecasting model for future predictions,
  (c) do both and synthesize an answer, or
  (d) just answer directly if no tool is needed.

This is the piece that distinguishes an "agent" from a simple RAG chatbot:
the model plans which tools to invoke and in what order, based on the
actual question asked, not a fixed script.

REQUIRES an LLM API key (OpenAI by default). Set the OPENAI_API_KEY
environment variable before running. This code cannot be executed inside
a sandboxed environment with no internet access to LLM providers -- it's
designed to run on your own machine.

Run: OPENAI_API_KEY=sk-... python agent/agent.py
"""
import os
import sys
import json
from typing import Annotated, TypedDict

from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

# Insert the PROJECT ROOT (not this file's own directory) onto sys.path,
# and always import via the full package path (agent.sql_tool, not
# sql_tool). Inserting a subpackage's own directory is a classic trap:
# this file is itself named agent/agent.py, so if the "agent/" directory
# were placed on sys.path directly, `import agent` would resolve to this
# single file instead of the agent package -- silently breaking every
# other module that expects `agent` to be a package. Always point at the
# project root instead.
PROJECT_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, PROJECT_ROOT)
from agent.sql_tool import run_sql_query  # noqa: E402
from agent.forecast_tool import forecast_revenue  # noqa: E402


# -----------------------------
# Tool definitions the agent can call
# -----------------------------
@tool
def query_warehouse(sql: str) -> str:
    """
    Run a read-only SQL SELECT query against the retail data warehouse to
    answer questions about historical sales, revenue, products, stores,
    customers, or trends. Only SELECT statements are permitted.

    Schema (star schema):
    fact_sales(transaction_id, date_key, store_id, product_id, customer_id,
      quantity, unit_price, discount_pct, discount_amount, gross_amount,
      net_amount, payment_method, is_return)
    dim_date(date_key, full_date, year, quarter, month, month_name,
      day_of_month, day_of_week, day_name, is_weekend, is_holiday_season)
    dim_store(store_id, store_name, region, city, opened_date, store_size_sqft)
    dim_product(product_id, product_name, category, sub_type, unit_cost,
      unit_price, supplier)
    dim_customer(customer_id, customer_name, email, signup_date,
      loyalty_tier, region) -- customer_id = -1 means guest checkout

    Join fact_sales to each dim table on the matching _id / date_key column.
    """
    result = run_sql_query(sql)
    return json.dumps(result, default=str)


@tool
def get_revenue_forecast(days_ahead: int) -> str:
    """
    Get a forecasted total net revenue for a future date, `days_ahead`
    days from the most recent data in the warehouse. Valid for 1-14 days
    ahead. Use this for any question about FUTURE revenue, projections,
    or forecasts -- not for historical/past data (use query_warehouse
    for that instead).
    """
    result = forecast_revenue(days_ahead=days_ahead)
    return json.dumps(result, default=str)


TOOLS = [query_warehouse, get_revenue_forecast]

SYSTEM_PROMPT = """You are a Business Intelligence AI agent for a retail company.
You have access to two tools:
1. query_warehouse - for historical/past business data questions
2. get_revenue_forecast - for future revenue predictions

When answering:
- Decide which tool(s), if any, are needed based on the actual question.
- For questions combining past and future data (e.g. "how does next week's
  forecast compare to last week's actual revenue?"), call BOTH tools and
  synthesize the answer yourself.
- Always cite the concrete numbers the tools returned -- never make up figures.
- If a forecast is returned, mention the model's backtested accuracy so the
  user understands the confidence level, not just the raw number.
- Keep answers concise and business-focused, not technical jargon.
"""


class AgentState(TypedDict):
    messages: Annotated[list, add_messages]


def build_agent(provider="gemini", model_name=None):
    """
    provider: "gemini" (recommended -- has a genuine free tier, no credit
              card needed) or "openai" (requires a paid API key).
    """
    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        # Model names change fast on Google's side -- if this ever 404s again,
        # check https://ai.google.dev/gemini-api/docs/models for the current
        # free-tier model name and update here.
        llm = ChatGoogleGenerativeAI(model=model_name or "gemini-3.6-flash", temperature=0)
    elif provider == "openai":
        from langchain_openai import ChatOpenAI
        llm = ChatOpenAI(model=model_name or "gpt-4o-mini", temperature=0)
    else:
        raise ValueError(f"Unknown provider: {provider}. Use 'gemini' or 'openai'.")

    llm_with_tools = llm.bind_tools(TOOLS)

    def call_model(state: AgentState):
        messages = state["messages"]
        if not any(isinstance(m, SystemMessage) for m in messages):
            messages = [SystemMessage(content=SYSTEM_PROMPT)] + messages
        response = llm_with_tools.invoke(messages)
        return {"messages": [response]}

    graph = StateGraph(AgentState)
    graph.add_node("agent", call_model)
    graph.add_node("tools", ToolNode(TOOLS))
    graph.set_entry_point("agent")
    graph.add_conditional_edges("agent", tools_condition)
    graph.add_edge("tools", "agent")

    return graph.compile()


def _extract_text(content) -> str:
    """
    Normalize a LangChain message's .content into a plain string.

    Newer Gemini models (via langchain_google_genai) return .content as a
    LIST of structured blocks (e.g. [{'type': 'text', 'text': '...',
    'extras': {...}}]) rather than a plain string -- the 'extras' block
    can include large opaque signature data unrelated to the actual
    answer. Printing that raw structure (as earlier code did) buries the
    real answer in noise. This function extracts just the text.
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
            elif isinstance(block, str):
                parts.append(block)
        return "".join(parts)
    return str(content)


def ask(question: str, provider="gemini", model_name=None, verbose=True):
    """Convenience function: ask the agent one question, print the tool
    calls it makes along the way (useful for demoing/debugging), and
    return the final answer."""
    app = build_agent(provider=provider, model_name=model_name)
    result = app.invoke({"messages": [HumanMessage(content=question)]})

    if verbose:
        print(f"\nQ: {question}\n")
        for msg in result["messages"]:
            role = msg.__class__.__name__
            if role == "AIMessage" and getattr(msg, "tool_calls", None):
                for tc in msg.tool_calls:
                    print(f"  [agent decided to call tool: {tc['name']}({tc['args']})]")
            elif role == "ToolMessage":
                print(f"  [tool result: {msg.content[:200]}...]")

    final_answer = _extract_text(result["messages"][-1].content)
    if verbose:
        print(f"\nA: {final_answer}\n")
    return final_answer


if __name__ == "__main__":
    provider = "gemini" if os.environ.get("GOOGLE_API_KEY") else "openai" if os.environ.get("OPENAI_API_KEY") else None

    if provider is None:
        print("=" * 60)
        print("No API key found in environment.")
        print("This agent requires a real LLM API key to run. Recommended (free):")
        print("  1. Get a free key at https://aistudio.google.com/apikey")
        print("  2. export GOOGLE_API_KEY=your-key-here")
        print("Alternative (paid): export OPENAI_API_KEY=sk-...")
        print("=" * 60)
        sys.exit(1)

    print("=" * 60)
    print(f"Business Operations AI Agent — Demo (using {provider})")
    print("=" * 60)
    print("Note: Gemini's free tier is limited to ~20 requests/day, and each")
    print("question here costs 2+ requests. Running ONE question by default")
    print("to conserve your quota -- edit demo_questions below to try more.")
    print()

    demo_questions = [
        "What was our total revenue in December 2025, broken down by category?",
        # Uncomment these once you've confirmed the first one works, or if
        # you're on a plan/day with quota to spare:
        # "What's the revenue forecast for 7 days from now, and how confident should I be in that number?",
        # "Which region has the most Gold and Platinum loyalty customers?",
    ]
    for q in demo_questions:
        ask(q, provider=provider)
