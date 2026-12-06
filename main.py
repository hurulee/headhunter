import os
import sys
from datetime import datetime

from langchain_core.messages.utils import count_tokens_approximately

from config import create_llm, LM_STUDIO_BASE, KNOWLEDGE_DIR, LLM_PROVIDER, LLM_MODEL, CONTEXT_WINDOW
from agents.discovery import create_discovery_agent
from agents.research import create_research_agent
from agents.orchestrator import Orchestrator

# Set DEBUG_MESSAGES=1 to print the full message history after every turn. Handy
# for watching SummarizationMiddleware fire: the list grows, then suddenly
# collapses into a summary message plus the most recent few messages.
DEBUG_MESSAGES = os.environ.get("DEBUG_MESSAGES", "0") == "1"

# Set DEBUG_LOG_FILE=some.txt to mirror everything printed to the terminal into
# that file too (appended), so you can review a whole session without scrolling.
DEBUG_LOG_FILE = os.environ.get("DEBUG_LOG_FILE")


class _Tee:
    """Write everything sent to stdout to several streams (console + file)."""

    def __init__(self, *streams):
        self._streams = streams

    def write(self, data):
        for stream in self._streams:
            stream.write(data)
            stream.flush()
        return len(data)

    def flush(self):
        for stream in self._streams:
            stream.flush()


def _is_summary(message):
    # SummarizationMiddleware injects its summary as a HumanMessage tagged with
    # this marker (see langchain .../middleware/summarization.py).
    return getattr(message, "additional_kwargs", {}).get("lc_source") == "summarization"


def _summary_message(messages):
    for m in messages:
        if _is_summary(m):
            return m
    return None


def _last_prompt_tokens(messages):
    # The model reports how many prompt tokens it actually processed for the most
    # recent call. After SummarizationMiddleware fires, the history sent to the
    # model shrinks, so this number drops -- the clearest metric of it working.
    for m in reversed(messages):
        usage = getattr(m, "usage_metadata", None)
        if usage and usage.get("input_tokens"):
            return usage["input_tokens"]
    return None


def dump_messages(messages):
    print(f"\n[messages: {len(messages)} in thread]")
    for i, m in enumerate(messages):
        content = m.content if isinstance(m.content, str) else str(m.content)
        preview = content.replace("\n", " ")[:90]
        tags = []
        if _is_summary(m):
            tags.append("SUMMARY")
        tool_calls = getattr(m, "tool_calls", None)
        if tool_calls:
            tags.append(f"tool_calls={len(tool_calls)}")
        suffix = f"  <{', '.join(tags)}>" if tags else ""
        print(f"  {i:>2}. {type(m).__name__:16} {preview!r}{suffix}")
    print()

llm = create_llm()
print(f"Using {LLM_PROVIDER} / {LLM_MODEL}")

print("Initializing agents...")
discovery_agent = create_discovery_agent(llm, LM_STUDIO_BASE, KNOWLEDGE_DIR)
research_agent = create_research_agent(llm, LM_STUDIO_BASE, KNOWLEDGE_DIR)

orchestrator = Orchestrator(llm, {
    "DISCOVERY": discovery_agent,
    "RESEARCH": research_agent,
})

if __name__ == "__main__":
    log_fh = None
    if DEBUG_LOG_FILE:
        # "w" truncates on open, so each launch starts a fresh log (rather than
        # appending every session to one ever-growing file).
        log_fh = open(DEBUG_LOG_FILE, "w", encoding="utf-8")
        sys.stdout = _Tee(sys.__stdout__, log_fh)
        print(f"\n===== session started {datetime.now():%Y-%m-%d %H:%M:%S} =====")

    print("Career Guidance Agent (type 'quit' to exit)")
    print("-" * 40)

    prev_summary = None
    # Token ledgers for the debug block. `seen_tokens` records every non-summary
    # message we've ever observed (keyed by id) so we can reconstruct how large the
    # prompt WOULD be if summarization had never discarded anything -- the
    # counterfactual "without summarization" spend.
    seen_tokens = {}
    cumulative_with = 0      # real prompt tokens actually billed across the session
    cumulative_without = 0   # estimated prompt tokens had summarization never run
    prev_stripped = 0        # tokens summarization had removed as of the previous turn
    while True:
        user_input = input("\nYou: ")
        # The terminal echoes typed input, but that echo doesn't pass through
        # stdout, so record it in the log file explicitly.
        if log_fh:
            log_fh.write(user_input + "\n")
            log_fh.flush()
        if user_input.lower() in ("quit", "exit", "q"):
            break

        config = {"configurable": {"thread_id": "main"}}
        response = orchestrator.invoke(user_input, config, collect_history=DEBUG_MESSAGES)

        if DEBUG_MESSAGES:
            msgs = response["messages"]

            # Remember every non-summary message's size so we can reconstruct the
            # full, un-summarized history. Use the orchestrator's `_all_messages`
            # (every message that existed at any point this turn) rather than only
            # the final thread, so messages summarized away within a single invoke
            # -- e.g. a large tool result -- still count. Approximate counts are
            # fine; they only need to be consistent between the two sides.
            history = response.get("_all_messages", msgs)
            for m in history:
                if _is_summary(m):
                    continue
                key = m.id or f"{type(m).__name__}:{hash(str(m.content))}"
                seen_tokens.setdefault(key, count_tokens_approximately([m]))

            live_tokens = count_tokens_approximately(msgs)       # current (summarized) thread
            would_be_tokens = sum(seen_tokens.values())          # full, un-summarized thread
            stripped = max(0, would_be_tokens - live_tokens)     # tokens summarization has removed

            # Real prompt the model processed this turn (post-summarization) = actual spend.
            # Without summarization the stripped tokens would still be re-sent on top of it.
            prompt_tokens = _last_prompt_tokens(msgs)
            actual = prompt_tokens if prompt_tokens is not None else live_tokens
            cumulative_with += actual
            cumulative_without += actual + stripped

            # SummarizationMiddleware fires when a summary message appears, or when an
            # existing summary is rewritten (it re-summarizes as the conversation keeps
            # growing). The message count does NOT reliably drop, because `keep` retains
            # recent messages and new ones are added the same turn -- so detect the
            # summary message itself instead.
            summary_msg = _summary_message(msgs)
            summary = summary_msg.content if summary_msg else None
            if summary and summary != prev_summary:
                summary_tokens = count_tokens_approximately([summary_msg])
                net_saved = stripped - prev_stripped             # this fire's net reduction
                condensed = net_saved + summary_tokens           # older tokens folded in
                print("\n*** SummarizationMiddleware fired: older turns condensed "
                      "into a summary message ***")
                print(f"    condensed ~{condensed} tokens of history into a "
                      f"{summary_tokens}-token summary (live context -{net_saved} tokens)")
                # Print the full summary (not the 90-char preview dump_messages
                # shows) so sections like COMPLETED ACTIONS are visible for review.
                print("    --- summary content ---")
                print(summary)
                print("    --- end summary content ---")
            prev_summary = summary
            prev_stripped = stripped

            if prompt_tokens is not None:
                pct = 100 * prompt_tokens / CONTEXT_WINDOW
                print(f"[context: {prompt_tokens} / {CONTEXT_WINDOW} prompt tokens "
                      f"({pct:.1f}% of window)]")

            saved_total = cumulative_without - cumulative_with
            pct_saved = 100 * saved_total / cumulative_without if cumulative_without else 0
            print(f"[cumulative prompt tokens -- with summarization: {cumulative_with} | "
                  f"without (est.): {cumulative_without} | saved: {saved_total} "
                  f"({pct_saved:.1f}%)]")

            dump_messages(msgs)

        final_message = ""
        for msg in reversed(response["messages"]):
            if msg.content:
                final_message = msg.content
                break

        if not final_message:
            print("\n[DEBUG] Empty response. Dumping last message for diagnosis:")
            last = response["messages"][-1]
            meta = getattr(last, "response_metadata", {}) or {}
            extra = getattr(last, "additional_kwargs", {}) or {}
            print(f"[DEBUG]   type            = {type(last).__name__}")
            print(f"[DEBUG]   content         = {last.content!r}")
            print(f"[DEBUG]   tool_calls      = {getattr(last, 'tool_calls', None)}")
            print(f"[DEBUG]   finish_reason   = {meta.get('finish_reason')}")
            print(f"[DEBUG]   token_usage     = {meta.get('token_usage')}")
            reasoning = extra.get("reasoning_content")
            if reasoning:
                print(f"[DEBUG]   reasoning_content (first 500 chars):\n{reasoning[:500]}")
            print(f"[DEBUG]   total messages in thread = {len(response['messages'])}")

        print(f"Agent: {final_message}")

    if log_fh:
        print(f"===== session ended {datetime.now():%Y-%m-%d %H:%M:%S} =====")
        sys.stdout = sys.__stdout__
        log_fh.close()
