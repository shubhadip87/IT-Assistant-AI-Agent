"""Offline stand-ins for OpenAI: a bag-of-words embedder and a scripted chat model."""
import re
import zlib

import numpy as np
from langchain_core.messages import AIMessage, ToolMessage

from agent.graph import ScopeDecision

_STOP = {"the", "a", "an", "of", "to", "is", "are", "my", "i", "on", "in", "and", "or", "it", "do", "does",
         "what", "how", "me", "for", "with", "not", "can", "cannot", "you", "your", "that", "this", "be", "at"}


class FakeEmbedder:
    """Hashing bag-of-words vectors: shared words => similar vectors, no shared words => ~0."""
    dim = 512

    def _vec(self, text: str) -> list[float]:
        v = np.zeros(self.dim, dtype="float32")
        for tok in re.findall(r"[a-z0-9]+", text.lower()):
            if tok not in _STOP:
                v[zlib.crc32(tok.encode()) % self.dim] += 1.0
        return v.tolist()

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


class FakeChat:
    """Scripted replacement for ChatOpenAI used by the graph tests."""

    def __init__(self, category="it_support", final_text=None):
        self.category = category
        self.final_text = final_text      # None => echo the first citation ID found in the tool result
        self.calls = []
        self.model_inputs = []
        self.summary_inputs = []

    def invoke(self, messages):
        self.summary_inputs.append(messages)
        return AIMessage(content="The user is troubleshooting VPN connectivity.")

    def with_structured_output(self, schema):
        outer = self

        class _Router:
            def invoke(self, _messages):
                return ScopeDecision(category=outer.category)
        return _Router()

    def bind_tools(self, tools, tool_choice=None):
        outer = self

        class _Bound:
            def invoke(self, messages):
                outer.calls.append(tool_choice)
                outer.model_inputs.append(messages)
                last = messages[-1]
                if isinstance(last, ToolMessage):
                    if outer.final_text is not None:
                        return AIMessage(content=outer.final_text)
                    ids = re.findall(r"\[([A-Z]+-[A-Z0-9-]*\d+)\]", str(last.content))
                    cite = f" [{ids[0]}]" if ids else ""
                    return AIMessage(content=f"Here are the steps from the knowledge base.{cite}")
                if tool_choice == "knowledge_search":
                    return AIMessage(content="", tool_calls=[{"name": "knowledge_search", "id": "call_1",
                                                              "args": {"query": str(last.content)}}])
                return AIMessage(content=outer.final_text or "Generic answer from the model's own knowledge.")
        return _Bound()
