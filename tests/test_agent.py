"""
test_agent.py — Unit tests for the LangGraph agent.

Tests routing logic and state management.
The LLM and retrieval components are mocked — no API calls.
"""

from unittest.mock import MagicMock, patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

import agent as agent_module


# ---------------------------------------------------------------------------
# should_continue router
# ---------------------------------------------------------------------------

def test_should_continue_returns_tools_when_tool_call_present():
    """If the last message has tool_calls, the router should go to the tools node."""
    tool_call = {"name": "hybrid_retrieve", "args": {"question": "test"}, "id": "call_123", "type": "tool_call"}
    mock_ai_message = AIMessage(content="", tool_calls=[tool_call])

    state = {
        "messages": [mock_ai_message],
        "iteration_count": 1,
        "retrieved_chunks": [],
    }

    result = agent_module.should_continue(state)
    assert result == "tools"


def test_should_continue_returns_end_when_no_tool_calls():
    """If the last message has no tool_calls, the router should end."""
    from langgraph.graph import END
    ai_message = AIMessage(content="Kevlar has high tensile strength.")

    state = {
        "messages": [ai_message],
        "iteration_count": 1,
        "retrieved_chunks": [],
    }

    result = agent_module.should_continue(state)
    assert result == END


# ---------------------------------------------------------------------------
# ask — integration (mocked agent)
# ---------------------------------------------------------------------------

def test_ask_returns_answer_dict():
    """ask() should return a dict with 'answer', 'iterations', 'messages'."""
    mock_agent = MagicMock()
    mock_agent.invoke.return_value = {
        "messages": [AIMessage(content="Kevlar is an aramid fiber with high strength.")],
        "iteration_count": 2,
        "retrieved_chunks": [],
    }

    result = agent_module.ask("What is Kevlar?", mock_agent)

    assert "answer" in result
    assert "iterations" in result
    assert "messages" in result
    assert result["answer"] == "Kevlar is an aramid fiber with high strength."
    assert result["iterations"] == 2


def test_ask_invokes_agent_with_human_message():
    """ask() should call agent.invoke with a HumanMessage containing the question."""
    mock_agent = MagicMock()
    mock_agent.invoke.return_value = {
        "messages": [AIMessage(content="Answer here.")],
        "iteration_count": 1,
        "retrieved_chunks": [],
    }

    agent_module.ask("test question", mock_agent)

    call_args = mock_agent.invoke.call_args[0][0]
    assert "messages" in call_args
    assert isinstance(call_args["messages"][0], HumanMessage)
    assert call_args["messages"][0].content == "test question"


# ---------------------------------------------------------------------------
# MAX_ITERATIONS constant
# ---------------------------------------------------------------------------

def test_max_iterations_is_bounded():
    """MAX_ITERATIONS must be defined and reasonable (between 2 and 10)."""
    assert hasattr(agent_module, "MAX_ITERATIONS")
    assert 2 <= agent_module.MAX_ITERATIONS <= 10
