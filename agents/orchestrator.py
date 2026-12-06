from langchain_openai import ChatOpenAI

from prompts.orchestrator import ORCHESTRATOR_PROMPT


class Orchestrator:
    def __init__(self, llm: ChatOpenAI, agents: dict):
        self.llm = llm
        self.agents = agents

    def route(self, user_message: str) -> str:
        """Use the LLM to classify which agent should handle this message."""
        response = self.llm.invoke([
            {"role": "system", "content": ORCHESTRATOR_PROMPT},
            {"role": "user", "content": user_message},
        ])
        decision = response.content.strip().upper()
        if decision not in self.agents:
            return "DISCOVERY"
        return decision

    def invoke(self, user_message: str, config: dict, collect_history: bool = False):
        """Route the message to the appropriate agent and return its response.

        When ``collect_history`` is True the agent is streamed (rather than
        invoked) so we can capture every message that existed at any point during
        the turn -- including ones SummarizationMiddleware removed within this same
        invoke, e.g. a large tool result. Those are attached to the returned state
        as ``_all_messages`` so the debug token ledger's "without summarization"
        estimate isn't blind to mid-invoke removals. Normal operation is unchanged.
        """
        route_to = self.route(user_message)
        agent = self.agents[route_to]
        print(f"[Routed to: {route_to}]")
        inputs = {"messages": [{"role": "user", "content": user_message}]}

        if not collect_history:
            return agent.invoke(inputs, config)

        # stream_mode="values" yields the full state after each step; the last one
        # equals what invoke() would return. Union the messages across every step
        # (keyed like the debug ledger) to recover ones summarized away mid-turn.
        seen = {}
        final_state = None
        for state in agent.stream(inputs, config, stream_mode="values"):
            final_state = state
            for m in state.get("messages", []):
                key = m.id or f"{type(m).__name__}:{hash(str(m.content))}"
                seen.setdefault(key, m)

        result = dict(final_state) if final_state is not None else {"messages": []}
        result["_all_messages"] = list(seen.values())
        return result
