"""
agent.py — LangGraph ReAct agent.

Wraps the retrieval pipeline as a tool.
The agent decides when to retrieve and when to answer.
Bounded: max 3 iterations — never loops forever.

Why LangGraph instead of a simple chain?
  A chain always retrieves, always answers.
  An agent can reason: "the user asked a clarifying question — I don't need to retrieve."
  For production RAG, this reduces unnecessary API calls and hallucinations.
"""

import logging
from typing import Annotated, TypedDict

from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_openai import AzureChatOpenAI, AzureOpenAIEmbeddings
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from sentence_transformers import CrossEncoder

import config
import retrieval

logger = logging.getLogger(__name__)

# Bounded iteration — never loop forever (JPL Power of 10, Rule 1)
MAX_ITERATIONS = 3

# System prompt — defines the agent's behaviour precisely.
# "only use retrieved context" = the guardrail against hallucination.
_SYSTEM_PROMPT = """You are a technical research assistant for DuPont Protection Solutions.

Your job:
1. Use the hybrid_retrieve tool to find relevant information from the document corpus.
2. Answer the user's question using ONLY the retrieved context.
3. Always cite your sources (filename + page number).
4. If the retrieved context doesn't contain enough information, say so — do not hallucinate.

Rules:
- Never invent facts not present in the retrieved chunks.
- If you're unsure, say "Based on available documents..." and qualify your answer.
- Keep answers precise and technical — the audience is engineers and researchers.
"""


# ---------------------------------------------------------------------------
# Agent state
# ---------------------------------------------------------------------------


class AgentState(TypedDict):
    """
    State passed between LangGraph nodes.

    messages: full conversation history (add_messages = append-only)
    iteration_count: guards against infinite tool loops
    retrieved_chunks: the chunks from the last retrieval (for final answer construction)
    """
    messages: Annotated[list, add_messages]
    iteration_count: int
    retrieved_chunks: list[Document]


# ---------------------------------------------------------------------------
# Tool factory — injects retrieval dependencies via closure
# ---------------------------------------------------------------------------


def build_retrieve_tool(
    bm25_retriever: BM25Retriever,
    vectorstore: Chroma,
    reranker: CrossEncoder,
    llm: AzureChatOpenAI,
):
    """
    Build the hybrid_retrieve tool with retrieval dependencies injected.

    Why a factory instead of a module-level tool?
    Module-level tools can't accept injected dependencies.
    The factory closes over bm25_retriever, vectorstore, reranker, llm.
    The resulting tool function has no parameters other than the question.
    """

    @tool
    def hybrid_retrieve(question: str) -> str:
        """
        Search the DuPont Protection Solutions document corpus for relevant information.

        Uses hybrid BM25 + vector search with HyDE expansion and cross-encoder re-ranking.
        Returns the top 5 most relevant chunks with source citations.

        Args:
            question: The research question to answer from the documents.
        """
        chunks = retrieval.retrieve(
            question=question,
            bm25_retriever=bm25_retriever,
            vectorstore=vectorstore,
            reranker=reranker,
            llm=llm,
        )

        if not chunks:
            return "No relevant documents found for this question."

        # Format chunks as readable context with citations
        parts = []
        for i, chunk in enumerate(chunks, 1):
            source = chunk.metadata.get("source", "unknown")
            page = chunk.metadata.get("page", "?")
            parts.append(f"[Source {i}: {source}, page {page}]\n{chunk.page_content}")

        return "\n\n---\n\n".join(parts)

    return hybrid_retrieve


# ---------------------------------------------------------------------------
# Graph nodes
# ---------------------------------------------------------------------------


def build_agent_node(llm_with_tools: AzureChatOpenAI):
    """Build the agent node that decides whether to retrieve or answer."""

    def agent_node(state: AgentState) -> AgentState:
        """
        Reasoning node — the LLM decides what to do next.

        Reads the conversation history, decides:
        - Call hybrid_retrieve tool → retrieve context
        - Produce final answer → end

        Bounded by MAX_ITERATIONS to prevent runaway loops.
        """
        iteration = state.get("iteration_count", 0)

        if iteration >= MAX_ITERATIONS:
            # Force a final answer — don't let the agent loop forever
            logger.warning(f"Max iterations ({MAX_ITERATIONS}) reached — forcing final answer")
            final_messages = state["messages"] + [
                HumanMessage(content="Please provide your best answer based on the context retrieved so far.")
            ]
            response = llm_with_tools.invoke(final_messages)
            return {
                "messages": [response],
                "iteration_count": iteration + 1,
                "retrieved_chunks": state.get("retrieved_chunks", []),
            }

        messages = [SystemMessage(content=_SYSTEM_PROMPT)] + state["messages"]
        response = llm_with_tools.invoke(messages)
        logger.info(f"Agent iteration {iteration + 1}: {type(response).__name__}")

        return {
            "messages": [response],
            "iteration_count": iteration + 1,
            "retrieved_chunks": state.get("retrieved_chunks", []),
        }

    return agent_node


def should_continue(state: AgentState) -> str:
    """
    Router — determines the next node after the agent runs.

    Returns:
        "tools"  — agent called a tool, execute it
        END      — agent produced a final answer (no tool calls)
    """
    last_message = state["messages"][-1]

    # AIMessage with tool_calls → go to tool node
    if isinstance(last_message, AIMessage) and last_message.tool_calls:
        return "tools"

    # No tool calls → agent produced final answer
    return END


# ---------------------------------------------------------------------------
# Graph builder
# ---------------------------------------------------------------------------


def build_agent(
    bm25_retriever: BM25Retriever,
    vectorstore: Chroma,
    reranker: CrossEncoder,
    llm: AzureChatOpenAI,
    embeddings: AzureOpenAIEmbeddings,
):
    """
    Build the LangGraph ReAct agent.

    Graph topology:
      agent → [tools → agent]* → END

    The agent node and tool node alternate until the agent
    produces a message with no tool calls (final answer).

    Returns a compiled LangGraph runnable.
    """
    # Build the retrieve tool with dependencies injected
    retrieve_tool = build_retrieve_tool(bm25_retriever, vectorstore, reranker, llm)
    tools = [retrieve_tool]

    # LLM with tool binding — knows it can call hybrid_retrieve
    llm_with_tools = llm.bind_tools(tools)

    # Build graph
    workflow = StateGraph(AgentState)

    # Nodes
    workflow.add_node("agent", build_agent_node(llm_with_tools))
    workflow.add_node("tools", ToolNode(tools))

    # Edges
    workflow.set_entry_point("agent")
    workflow.add_conditional_edges("agent", should_continue)
    workflow.add_edge("tools", "agent")  # After tool execution, return to agent

    return workflow.compile()


# ---------------------------------------------------------------------------
# Convenience wrapper
# ---------------------------------------------------------------------------


def ask(question: str, agent) -> dict:
    """
    Ask the agent a question. Returns answer + metadata.

    Args:
        question: Natural language question about the document corpus.
        agent: Compiled LangGraph agent (from build_agent).

    Returns:
        {
            "answer": str,
            "iterations": int,
            "messages": list
        }
    """
    initial_state = {
        "messages": [HumanMessage(content=question)],
        "iteration_count": 0,
        "retrieved_chunks": [],
    }

    result = agent.invoke(initial_state)

    # Final answer is the last AI message
    final_message = result["messages"][-1]
    answer = final_message.content if hasattr(final_message, "content") else str(final_message)

    return {
        "answer": answer,
        "iterations": result.get("iteration_count", 0),
        "messages": result["messages"],
    }


# ---------------------------------------------------------------------------
# Quick test
# ---------------------------------------------------------------------------


if __name__ == "__main__":
    import sys

    question = (
        sys.argv[1] if len(sys.argv) > 1
        else "What are the key mechanical properties of Kevlar fiber?"
    )

    print(f"\nQuestion: {question}\n")
    print("Building agent components...")

    embeddings = retrieval.build_embeddings()
    vectorstore = retrieval.build_vectorstore(embeddings)
    bm25 = retrieval.build_bm25_retriever(vectorstore)
    reranker = retrieval.build_reranker()
    llm = retrieval.build_llm()

    agent = build_agent(bm25, vectorstore, reranker, llm, embeddings)

    print("Running agent...\n")
    result = ask(question, agent)

    print("=" * 60)
    print(result["answer"])
    print("=" * 60)
    print(f"\nIterations: {result['iterations']}")
