"""Honesty guard: no "done!" without a tool (active when computer use is on).

Real case: "Close paint and don't save the file" -> the chat model called no
tool and answered "Paint has been closed." while Paint was still open.
"""

import asyncio

from myagent_agent import computer_use as cu
from myagent_agent.brain import Brain
from myagent_agent.llm import Reply, ToolCall
from myagent_agent.safety import ActionLog, ConfirmationBroker
from myagent_agent.tools import Toolbox


class FakeLLM:
    def __init__(self, replies):
        self.replies = replies
        self.seen = []

    async def chat(self, messages, tools):
        self.seen.append(list(messages))
        return self.replies.pop(0)


def make(tmp_path, replies, guard=True):
    sent, opened = [], []

    async def emit(e):
        sent.append(e)

    async def youtube(q):
        return ("dQw4w9WgXcQ", "A Song")

    toolbox = Toolbox(None, emit=emit, opener=opened.append, youtube=youtube)
    llm = FakeLLM(replies)
    brain = Brain(llm, toolbox, emit, ConfirmationBroker(), ActionLog(tmp_path / "log.jsonl"))
    if guard:  # what server.py does when computer use is on
        brain.claim_guard = cu.claims_unbacked_action
        brain.claim_nudge = cu.CLAIM_NUDGE
        brain.claim_fallback = cu.CLAIM_FALLBACK
    return brain, llm, opened


def test_false_claim_gets_a_second_chance_to_really_do_it(tmp_path):
    brain, llm, opened = make(tmp_path, [
        Reply(content="Paint has been closed."),                          # the lie
        Reply(tool_calls=[ToolCall("play_youtube", {"query": "lofi"})]),  # now it uses a tool
        Reply(content="Playing it now."),
    ])
    answer = asyncio.run(brain.run("close paint and play lofi", "t1"))
    assert answer == "Playing it now."
    assert opened  # the tool really ran
    nudge = llm.seen[1][-1]
    assert nudge["role"] == "user" and "NOTHING has been done yet" in nudge["content"]


def test_repeated_false_claim_becomes_an_honest_answer(tmp_path):
    brain, _, _ = make(tmp_path, [
        Reply(content="Paint has been closed."),
        Reply(content="Done! Paint is now closed."),
    ])
    answer = asyncio.run(brain.run("Close paint and don't save the file", "t2"))
    assert answer == cu.CLAIM_FALLBACK


def test_normal_chat_is_untouched(tmp_path):
    brain, llm, _ = make(tmp_path, [Reply(content="Belle.")])
    assert asyncio.run(brain.run("What's my name?", "t3")) == "Belle."
    assert len(llm.seen) == 1  # no extra model call


def test_guard_is_off_without_computer_use(tmp_path):
    brain, _, _ = make(tmp_path, [Reply(content="Paint has been closed.")], guard=False)
    assert asyncio.run(brain.run("close paint", "t4")) == "Paint has been closed."  # original behaviour


def test_kittys_words_are_the_final_answer_not_a_rewrite(tmp_path):
    """Real case: Kitty said "Okay, I won't do that" and MyAgent answered
    "Paint isn't open right now" (it was open)."""
    sent = []

    async def emit(e):
        sent.append(e)

    async def fake_computer_task(args):
        return ("The computer task did NOT succeed. Kitty said: Okay, I won't do that. "
                "Stopping here." + cu._Job.REPORT_RULE)

    from myagent_agent.tools import Tool
    toolbox = Toolbox(None, emit=emit, opener=lambda u: None)
    toolbox.tools["computer_task"] = Tool("computer_task", "x", {"type": "object", "properties": {}},
                                          fake_computer_task)
    llm = FakeLLM([Reply(tool_calls=[ToolCall("computer_task", {"goal": "close paint"})]),
                   Reply(content="Paint isn't open right now.")])  # must NOT be used
    brain = Brain(llm, toolbox, emit, ConfirmationBroker(), ActionLog(tmp_path / "log.jsonl"))
    brain.tool_final_answer = cu.final_answer
    answer = asyncio.run(brain.run("Close Paint without saving the file.", "t5"))
    assert answer == "Okay, I won't do that. Stopping here."
    assert len(llm.seen) == 1  # no second model call, so no chance to rewrite it
    done = [e for e in sent if e["type"] == "agent.done"][-1]["payload"]
    assert done["ok"] is False
