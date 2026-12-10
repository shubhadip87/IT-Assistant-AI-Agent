from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from agent import graph as graph_module
from memory.conversation_memory import (
    conversation_turns,
    recent_context_messages,
    update_conversation_summary,
)


class SummaryModel:
    def __init__(self):
        self.calls = []

    def invoke(self, messages):
        self.calls.append(messages)
        return AIMessage(content=f"Summary revision {len(self.calls)}")


def _turn_messages(count):
    messages = []
    for index in range(count):
        messages.extend([
            HumanMessage(content=f"Question {index}"),
            AIMessage(content="", tool_calls=[{
                "name": "knowledge_search", "id": f"tool-{index}", "args": {"query": "q"},
            }]),
            ToolMessage(content="retrieved tool details", name="knowledge_search", tool_call_id=f"tool-{index}"),
            AIMessage(content=f"Answer {index}"),
        ])
    return messages


def test_recent_context_keeps_summary_recent_turns_and_current_tool_context():
    messages = _turn_messages(3)
    messages.append(HumanMessage(content="Current question"))
    messages.extend([
        AIMessage(content="", tool_calls=[{
            "name": "knowledge_search", "id": "current-tool", "args": {"query": "current"},
        }]),
        ToolMessage(content="current tool result", name="knowledge_search", tool_call_id="current-tool"),
    ])

    context = recent_context_messages(messages, "Earlier issue summary.", recent_turns=2)
    text = "\n".join(str(message.content) for message in context)

    assert isinstance(context[0], HumanMessage)
    assert "Earlier issue summary." in text
    assert "Question 0" not in text and "Answer 0" not in text
    assert "Question 1" in text and "Answer 2" in text
    assert "current tool result" in text


def test_summary_incrementally_compacts_turns_outside_recent_window():
    model = SummaryModel()
    messages = _turn_messages(12)
    summary, summarized_count = update_conversation_summary(
        messages, "", 0, model, "Answer 11", recent_turns=10,
    )

    assert summary == "Summary revision 1"
    assert summarized_count == 2
    assert "Question 0" in model.calls[0][1].content
    assert "Question 1" in model.calls[0][1].content
    assert "Question 2" not in model.calls[0][1].content

    same_summary, same_count = update_conversation_summary(
        messages, summary, summarized_count, model, "Answer 11", recent_turns=10,
    )
    assert (same_summary, same_count) == (summary, summarized_count)
    assert len(model.calls) == 1


def test_summary_adds_only_newly_older_turns():
    model = SummaryModel()
    messages = _turn_messages(12)
    summary, count = update_conversation_summary(messages, "", 0, model, "Answer 11")
    messages.extend([HumanMessage(content="Question 12"), AIMessage(content="Answer 12")])

    summary, count = update_conversation_summary(messages, summary, count, model, "Answer 12")

    assert summary == "Summary revision 2"
    assert count == 3
    assert "Question 2" in model.calls[1][1].content
    assert "Question 1" not in model.calls[1][1].content


def test_conversation_turns_excludes_tool_call_messages():
    turns = conversation_turns(_turn_messages(1))
    assert turns == [{"user": "Question 0", "assistant": "Answer 0"}]


def test_graph_checkpoints_summary_and_uses_summary_plus_recent_window(monkeypatch):
    summary_model = SummaryModel()
    monkeypatch.setattr(graph_module, "llm", summary_model)
    messages = _turn_messages(11)
    checkpoint_update = graph_module.response_guardrail_node({"messages": messages})
    assert checkpoint_update["conversation_summary"] == "Summary revision 1"
    assert checkpoint_update["summarized_turn_count"] == 1

    model_messages = []

    class AgentModel:
        def bind_tools(self, _tools):
            return self

        def invoke(self, messages):
            model_messages.extend(messages)
            return AIMessage(content="Answer.")

    monkeypatch.setattr(graph_module, "llm", AgentModel())
    graph_module.agent_node({
        "messages": messages + [HumanMessage(content="Current question")],
        "conversation_summary": checkpoint_update["conversation_summary"],
        "summarized_turn_count": checkpoint_update["summarized_turn_count"],
    })
    context = "\n".join(str(message.content) for message in model_messages)

    assert "Summary revision 1" in context
    assert "Question 0" not in context and "Question 1" in context
    assert "Question 10" in context and "Current question" in context
