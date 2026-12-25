import re
from typing import Annotated, Any, TypedDict

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

from goaified_assignment.agent.guardrails import acheck_input_guardrail, redact_pii
from goaified_assignment.config import Settings
from goaified_assignment.rag.retriever import rag_search
from goaified_assignment.tools.tickets import create_ticket

_SYSTEM_PROMPT = (
    "You are an internal HR and IT Helpdesk Assistant. "
    "Use `rag_search` to look up company HR and IT policies, use MCP tools to check "
    "employee profiles, leave balances, or existing tickets, and use `create_ticket` "
    "when a user needs a new HR or IT support ticket created. "
    "When answering from policy documents, cite sources using `[source_doc | section]`. "
    "If nothing in the HR/IT policies or employee records answers the question, reply: "
    '"I don\'t have that information in the HR/IT policies or employee records." '
    "Never expose sensitive PII such as SSNs, personal emails, phone numbers, or salaries. "
    "Always reply in plain text only—do not use Markdown formatting (no **bold**, *italics*, # headings, backticks, or markdown tables)."
)

_SOURCE_PATTERN = re.compile(r"\[([^\]|\n]+\|[^\]\n]+)\]")


def _strip_markdown(text: str) -> str:
    """Convert common Markdown formatting into clean plain text."""
    text = re.sub(r"```[^\n]*\n?", "", text)
    text = re.sub(r"`([^`\n]+)`", r"\1", text)
    text = re.sub(r"(?m)^#{1,6}\s+", "", text)
    text = re.sub(r"\*\*([^\*\n]+)\*\*", r"\1", text)
    text = re.sub(r"__([^_\n]+)__", r"\1", text)
    text = re.sub(r"(?<!\w)\*([^\*\n]+)\*(?!\w)", r"\1", text)
    text = re.sub(r"\[([^\]]+)\]\((https?://[^)]+)\)", r"\1 (\2)", text)

    cleaned_lines: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if re.fullmatch(r"\|?(?:\s*:?-{2,}:?\s*\|)+\s*:?-{0,}:?\s*\|?", stripped):
            continue
        if stripped.startswith("|") and stripped.endswith("|") and stripped.count("|") >= 2:
            cells = [cell.strip() for cell in stripped.strip("|").split("|") if cell.strip()]
            cleaned_lines.append(": ".join(cells) if len(cells) == 2 else " | ".join(cells))
        else:
            cleaned_lines.append(line)

    result = "\n".join(cleaned_lines)
    return re.sub(r"\n{3,}", "\n\n", result).strip()


class AgentState(TypedDict):
    """State carried across turns in the helpdesk LangGraph."""

    messages: Annotated[list[BaseMessage], add_messages]
    blocked: bool
    guardrail_reason: str | None
    sources: list[str]


def _extract_text(content: Any) -> str:
    """Normalize LangChain message content (str or content-block list) to str."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
        return "\n".join(parts)
    return str(content)


def _collect_citations(text: str) -> list[str]:
    seen: set[str] = set()
    sources: list[str] = []
    for match in _SOURCE_PATTERN.findall(text):
        cleaned = " | ".join(part.strip() for part in match.split("|", 1))
        if cleaned not in seen:
            seen.add(cleaned)
            sources.append(cleaned)
    return sources


def _extract_sources(messages: list[BaseMessage]) -> list[str]:
    """Extract unique `[source_doc | section]` citations from current-turn messages."""
    last_human_idx = -1
    for idx in range(len(messages) - 1, -1, -1):
        if isinstance(messages[idx], HumanMessage):
            last_human_idx = idx
            break

    turn_messages = messages[last_human_idx + 1 :] if last_human_idx >= 0 else messages

    last_ai: AIMessage | None = None
    for msg in reversed(turn_messages):
        if isinstance(msg, AIMessage):
            last_ai = msg
            break

    if last_ai is not None:
        ai_text = _extract_text(last_ai.content)
        lowered = ai_text.lower()
        if "don't have that information" in lowered or "do not have that information" in lowered:
            return []
        ai_sources = _collect_citations(ai_text)
        if ai_sources:
            return ai_sources

    seen: set[str] = set()
    sources: list[str] = []
    for msg in turn_messages:
        if isinstance(msg, ToolMessage):
            for citation in _collect_citations(_extract_text(msg.content)):
                if citation not in seen:
                    seen.add(citation)
                    sources.append(citation)

    return sources


@tool("rag_search")
def rag_search_tool(query: str, top_k: int = 4) -> str:
    """Search company HR and IT policy documents for relevant excerpts."""
    return rag_search(query=query, top_k=top_k)


@tool("create_ticket")
def create_ticket_tool(
    employee_id: str,
    category: str,
    subject: str,
    description: str,
    priority: str = "medium",
) -> dict[str, Any]:
    """Create an HR or IT support ticket for an employee."""
    return create_ticket(
        employee_id=employee_id,
        category=category,
        subject=subject,
        description=description,
        priority=priority,
    )


def build_helpdesk_graph(
    mcp_tools: list[Any],
    settings: Settings,
    llm: Any = None,
):
    """Build and compile the HR/IT helpdesk LangGraph with guardrails and MemorySaver."""
    base_llm = llm or ChatGroq(
        model=settings.llm_model,
        api_key=settings.groq_api_key,
        temperature=0,
    )
    all_tools = [rag_search_tool, create_ticket_tool, *mcp_tools]
    llm_with_tools = base_llm.bind_tools(all_tools)

    async def input_guardrail_node(state: AgentState) -> dict[str, Any]:
        human_messages = [
            msg for msg in state["messages"] if isinstance(msg, HumanMessage)
        ]
        latest_human = _extract_text(human_messages[-1].content) if human_messages else ""
        has_history = len(human_messages) > 1

        allowed, reason, refusal = await acheck_input_guardrail(
            latest_human,
            llm=base_llm,
            has_history=has_history,
        )
        if not allowed:
            return {
                "blocked": True,
                "guardrail_reason": reason,
                "sources": [],
                "messages": [AIMessage(content=refusal or "")],
            }

        return {
            "blocked": False,
            "guardrail_reason": None,
            "sources": [],
        }

    def route_after_input(state: AgentState) -> str:
        if state.get("blocked"):
            return END
        return "agent"

    async def agent_node(state: AgentState) -> dict[str, Any]:
        messages = list(state["messages"])
        if not messages or not isinstance(messages[0], SystemMessage):
            messages = [SystemMessage(content=_SYSTEM_PROMPT), *messages]

        if hasattr(llm_with_tools, "ainvoke"):
            response = await llm_with_tools.ainvoke(messages)
        else:
            response = llm_with_tools.invoke(messages)

        return {"messages": [response]}

    def output_guardrail_node(state: AgentState) -> dict[str, Any]:
        messages = state["messages"]
        sources = _extract_sources(messages)

        last_ai: AIMessage | None = None
        for msg in reversed(messages):
            if isinstance(msg, AIMessage):
                last_ai = msg
                break

        if last_ai is None:
            return {"sources": sources}

        cleaned = _strip_markdown(redact_pii(_extract_text(last_ai.content)))
        updated_ai = AIMessage(id=last_ai.id, content=cleaned)
        return {
            "messages": [updated_ai],
            "sources": sources,
        }

    builder = StateGraph(AgentState)
    builder.add_node("input_guardrail", input_guardrail_node)
    builder.add_node("agent", agent_node)
    builder.add_node("tools", ToolNode(all_tools))
    builder.add_node("output_guardrail", output_guardrail_node)

    builder.add_edge(START, "input_guardrail")
    builder.add_conditional_edges(
        "input_guardrail",
        route_after_input,
        {"agent": "agent", END: END},
    )
    builder.add_conditional_edges(
        "agent",
        tools_condition,
        {"tools": "tools", END: "output_guardrail"},
    )
    builder.add_edge("tools", "agent")
    builder.add_edge("output_guardrail", END)

    return builder.compile(checkpointer=MemorySaver())


async def run_agent(
    graph: Any,
    message: str,
    session_id: str = "default",
) -> dict[str, Any]:
    """Execute the compiled helpdesk graph for a single user message."""
    config = {"configurable": {"thread_id": session_id}}
    result = await graph.ainvoke(
        {"messages": [HumanMessage(content=message)]},
        config=config,
    )

    answer = ""
    for msg in reversed(result.get("messages", [])):
        if isinstance(msg, AIMessage):
            answer = _extract_text(msg.content)
            break

    return {
        "answer": answer,
        "sources": result.get("sources", []),
        "blocked": bool(result.get("blocked", False)),
        "guardrail_reason": result.get("guardrail_reason"),
    }
