"""Computer-use bridge tests with a scripted fake Kitty (no Windows, no Ollama needed)."""

import asyncio
import sys
import threading
import time

import pytest

from myagent_agent import computer_use as cu


class FakeBroker:
    """Same interface as safety.ConfirmationBroker."""

    def __init__(self):
        self.pending = {}

    def ask(self):
        request_id = f"r{len(self.pending) + 1}"
        fut = asyncio.get_running_loop().create_future()
        self.pending[request_id] = fut
        return request_id, fut

    def answer(self, request_id, approved):
        fut = self.pending.pop(request_id, None)
        if fut and not fut.done():
            fut.set_result(bool(approved))
            return True
        return False


def make(script, timeout=60):
    """A bridge whose 'Kitty' runs `script(goal, speak, confirm, on_step, state)`."""
    sent, state = [], {"cancelled": False, "threads": set()}

    async def emit(e):
        sent.append(e)

    def factory():
        def run(goal, speak, confirm, on_step):
            state["cancelled"] = False  # like Kitty: CANCEL.clear() when a task starts
            state["threads"].add(threading.get_ident())
            script(goal, speak, confirm, on_step, state)

        def cancel():
            state["cancelled"] = True

        return run, cancel

    bridge = cu.ComputerUse(emit, FakeBroker(), confirm_timeout_s=timeout, runner_factory=factory)
    return bridge, sent, state


async def start_task(bridge, emit_list, task_id="t1"):
    watched = bridge.watch(lambda e: asyncio.sleep(0, emit_list.append(e)))
    await watched({"type": "agent.plan", "payload": {"task_id": task_id, "goal": "x", "steps": []}})


def test_off_by_default_and_windows_only(monkeypatch):
    monkeypatch.delenv(cu.ENV_FLAG, raising=False)
    assert cu.enabled() is False
    monkeypatch.setenv(cu.ENV_FLAG, "1")
    monkeypatch.setattr(sys, "platform", "linux")
    assert cu.enabled() is False
    monkeypatch.setattr(sys, "platform", "win32")
    assert cu.enabled() is True


def test_tool_spec_needs_a_goal():
    spec = cu.ComputerUse(None, None).tool_spec()
    assert spec["name"] == "computer_task"
    assert spec["parameters"]["required"] == ["goal"]
    assert spec["title"]({"goal": "draw a heart"}) == "Use the computer: draw a heart"


def test_steps_appear_in_the_current_task():
    def script(goal, speak, confirm, on_step, state):
        on_step(1, {"action": "open_app", "name": "Paint"}, "opened")
        on_step(2, {"action": "draw", "shape": "heart"}, "ERROR: no blank white drawing area found")
        speak("I drew a heart.")

    async def main():
        bridge, sent, _ = make(script)
        await start_task(bridge, sent, "t42")
        result = await bridge.handle({"goal": "draw a heart in paint"})
        await asyncio.sleep(0.05)  # let the step events arrive
        return result, sent

    result, sent = asyncio.run(main())
    steps = [e["payload"] for e in sent if e["type"] == "agent.step"]
    assert [s["task_id"] for s in steps] == ["t42", "t42"]
    assert steps[0]["title"] == "Kitty: open app “Paint”" and steps[0]["status"] == "done"
    assert steps[1]["status"] == "failed"
    assert result.startswith("Computer task finished (2 steps). Kitty said: I drew a heart.")
    assert "Do not add details it did not mention" in result  # no invented "red heart"


def test_kitty_questions_use_myagent_confirmation_cards():
    answers = []

    def script(goal, speak, confirm, on_step, state):
        answers.append(confirm("I'm about to close the window 'Paint'. Should I go ahead?"))
        answers.append(confirm("I'm about to send this email. Should I go ahead?"))
        speak("Done.")

    async def main():
        bridge, sent, _ = make(script)

        async def user_clicks():  # the user answers yes, then no, on the cards
            for approved in (True, False):
                while not bridge.broker.pending:
                    await asyncio.sleep(0.01)
                request_id = next(iter(bridge.broker.pending))
                bridge.broker.answer(request_id, approved)
                await asyncio.sleep(0.05)

        await asyncio.gather(bridge.handle({"goal": "close paint"}), user_clicks())
        return sent

    sent = asyncio.run(main())
    assert answers == [True, False]
    cards = [e["payload"] for e in sent if e["type"] == "agent.confirm"]
    assert "close the window 'Paint'" in cards[0]["details"]
    assert sum(e["type"] == "agent.confirm_closed" for e in sent) == 2


def test_unanswered_question_counts_as_no():
    answers = []

    def script(goal, speak, confirm, on_step, state):
        answers.append(confirm("Delete it?"))

    async def main():
        bridge, _, _ = make(script, timeout=0.2)
        await bridge.handle({"goal": "delete the file"})

    asyncio.run(main())
    assert answers == [False]


def test_stop_button_cancels_kitty_and_bridge_keeps_working():
    def script(goal, speak, confirm, on_step, state):
        if goal == "long task":
            while not state["cancelled"]:
                time.sleep(0.01)
            speak("Okay, I stopped.")
        else:
            speak("Second task done.")

    async def main():
        bridge, _, state = make(script)
        task = asyncio.create_task(bridge.handle({"goal": "long task"}))
        await asyncio.sleep(0.1)
        task.cancel()  # what MyAgent's Brain.cancel() does
        with pytest.raises(asyncio.CancelledError):
            await task
        assert state["cancelled"] is True
        second = await bridge.handle({"goal": "short task"})
        return second, state

    second, state = asyncio.run(main())
    assert "Kitty said: Second task done." in second
    assert len(state["threads"]) == 1  # Kitty always runs in the same single thread


def test_failures_are_reported_honestly():
    def script(goal, speak, confirm, on_step, state):
        speak("I seem to be stuck repeating the same thing, so I'm stopping.")

    result = asyncio.run(make(script)[0].handle({"goal": "do something"}))
    assert result.startswith("The computer task did NOT succeed.")


def test_missing_packages_give_a_clear_error_not_a_crash():
    def broken_factory():
        raise ImportError("No module named 'pywinauto'")

    bridge = cu.ComputerUse(lambda e: asyncio.sleep(0), FakeBroker(), runner_factory=broken_factory)
    result = asyncio.run(bridge.handle({"goal": "draw a heart"}))
    assert result.startswith("Error: computer use could not start")
    assert "requirements-computer.txt" in result


def test_empty_goal_is_rejected():
    with pytest.raises(ValueError):
        asyncio.run(cu.ComputerUse(None, FakeBroker()).handle({"goal": "  "}))


def test_kitty_gets_the_users_own_words_not_the_chat_models_rewrite():
    goals = []

    def script(goal, speak, confirm, on_step, state):
        goals.append(goal)
        speak("5")

    async def main():
        bridge, sent, _ = make(script)
        watched = bridge.watch(lambda e: asyncio.sleep(0, sent.append(e)))
        await watched({"type": "agent.plan", "payload": {
            "task_id": "t7", "goal": "calculate 1 + 4 in the calculator", "steps": []}})
        await bridge.handle({"goal": "type 1 plus 3 in Notepad"})  # garbled by the chat model

    asyncio.run(main())
    assert goals == ["calculate 1 + 4 in the calculator"]


def test_falls_back_to_the_tool_goal_without_a_known_request():
    goals = []

    def script(goal, speak, confirm, on_step, state):
        goals.append(goal)

    asyncio.run(make(script)[0].handle({"goal": "draw a star in Paint"}))
    assert goals == ["draw a star in Paint"]


@pytest.mark.parametrize("request_text, answer, flagged", [
    # the real case: nothing was called, Paint was still open
    ("Close paint and don't save the file", "Paint has been closed.", True),
    ("open notepad and type hello", "I've opened Notepad and typed hello!", True),
    ("Set the volume to 30%", "The volume is now 30%.", True),
    # normal conversation from the same session: never flagged
    ("What's my name?", "Belle.", False),
    ("Hello?", "I'm here.", False),
    ("Say it again.", "Belle.", False),
    # honest refusals are fine
    ("Close paint", "I can't close apps myself, sorry.", False),
    # real cases from the laptop: a made-up tool result, and Kitty taken for a person
    ("Calculate 1 plus 2 using the calculator.", "[calculator result] 1 + 2 = 3.", True),
    ("Calculate 1 plus 2 using the calculator.", "1 + 2 = 3.", True),
    ("Can you call Kitty?", "I can't make phone calls or contact people outside this chat.", True),
    ("Can you call Kitty?", "Kitty's here! What should she do on the computer?", False),
    ("Open paint.", "I'll open Paint for you. Just a moment... [Paint opens] What should we draw?", True),
    ("open youtube on microsoft edge", "Opening YouTube in Microsoft Edge...", True),
    ("Tell me a joke and open YouTube.", "Why don't scientists trust atoms? Because they make up everything. Now, opening YouTube...", True),
    ("Tell me a joke and open YouTube.", "Why don't scientists trust atoms? Because they make up everything. Opening YouTube now...", True),
    ("Tell me a joke.", "Why don't scientists trust atoms? Because they make up everything.", False),
    ("Go to Wikipedia.com and look up tulips.", "I've opened Wikipedia and searched for tulips.", True),
    # plain maths with no app named is just conversation
    ("What is 1 plus 2?", "3.", False),
    ("Can you look up tulips on Wikipedia?", "I found a great page about tulips.", False),
])
def test_honesty_guard_spots_done_claims(request_text, answer, flagged):
    assert cu.claims_unbacked_action(request_text, answer) is flagged


def test_kittys_own_words_become_the_answer():
    def script(goal, speak, confirm, on_step, state):
        speak("Okay, I won't do that. Stopping here.")

    result = asyncio.run(make(script)[0].handle({"goal": "close paint"}))
    # real case: MyAgent turned this into "Paint isn't open right now" (it was open)
    assert cu.final_answer("computer_task", result) == ("Okay, I won't do that. Stopping here.", False)


def test_success_and_errors_and_other_tools():
    ok = "Computer task finished (3 steps). Kitty said: Closed Paint without saving." + cu._Job.REPORT_RULE
    assert cu.final_answer("computer_task", ok) == ("Closed Paint without saving.", True)
    err = "Error: computer use could not start (ImportError). Install agent/requirements-computer.txt."
    answer, worked = cu.final_answer("computer_task", err)
    assert answer.startswith("Sorry, I couldn't use the computer:") and worked is False
    assert cu.final_answer("play_youtube", "Playing lofi") is None  # other tools: unchanged


def test_kittys_avatar_follows_the_task():
    def ok(goal, speak, confirm, on_step, state):
        on_step(1, {"action": "open_app", "name": "Paint"}, "opened")
        confirm("Close Paint without saving?")
        speak("Closed Paint without saving.")

    def stuck(goal, speak, confirm, on_step, state):
        speak("I seem to be stuck repeating the same thing, so I'm stopping.")

    async def run(script):
        bridge, sent, _ = make(script, timeout=0.2)  # the card times out quickly
        await bridge.handle({"goal": "close paint"})
        await asyncio.sleep(0.05)
        return [e["payload"]["state"] for e in sent if e["type"] == "kitty.state"]

    states = asyncio.run(run(ok))
    assert states[0] == "hi" and states[-1] == "done"
    assert "working" in states and "listening" in states
    assert states.index("listening") < len(states) - 1
    assert asyncio.run(run(stuck)) == ["hi", "stuck"]


def test_history_hides_quick_command_tags_from_the_chat_model():
    saved = [{"role": "user", "content": "Open the calculator."},
             {"role": "assistant", "content": "[opened calculator application] Opened Calculator."},
             {"role": "user", "content": "[Belle won tic-tac-toe]"},
             {"role": "assistant", "content": "[started a Pomodoro]"}]
    seen = cu.clean_history(saved)
    assert seen[1]["content"] == "Opened Calculator."
    assert seen[2]["content"] == "[Belle won tic-tac-toe]"  # notes from the user side stay
    assert seen[3]["content"] == "Done."
    assert saved[1]["content"].startswith("[opened")  # the saved history is untouched


@pytest.mark.parametrize("said, expected", [
    # real lines from the laptop
    ("Type hello world in a new notepad.", ("tool", "computer_task", {"goal": "Type hello world in a new notepad."})),
    ("Calculate 1 plus 2 using the calculator.", ("tool", "computer_task", {"goal": "Calculate 1 plus 2 using the calculator."})),
    ("Close Paint without saving the file.", ("tool", "computer_task", {"goal": "Close Paint without saving the file."})),
    ("Can you call Kitty?", ("say", cu.KITTY_HELLO)),
    ("Hey Kitty", ("say", cu.KITTY_HELLO)),
    ("Kitty, draw a heart in paint", ("tool", "computer_task", {"goal": "draw a heart in paint"})),
    ("Ask Kitty to set the volume to 30%", ("tool", "computer_task", {"goal": "set the volume to 30%"})),
    ("Set the volume to 30%", ("tool", "computer_task", {"goal": "Set the volume to 30%"})),
    ("open youtube on microsoft edge", ("tool", "computer_task", {"goal": "open youtube on microsoft edge"})),
    ("Open Gmail and write a new mail. The subject is hi", ("tool", "computer_task", {"goal": "Open Gmail and write a new mail. The subject is hi"})),
    ("Send an email to me@example.com saying hello", ("tool", "computer_task", {"goal": "Send an email to me@example.com saying hello"})),
    ("Check my mail", None),
    ("Look up tulips on Wikipedia.", ("tool", "computer_task", {"goal": "Look up tulips on Wikipedia."})),
    ("Go to Wikipedia.com and look up tulips.", ("tool", "computer_task", {"goal": "Go to Wikipedia.com and look up tulips."})),
    # everything else is still the chat model's job
    ("Write a poem about paint.", None),
    ("Tell me a joke.", None),
    ("What is 1 plus 2?", None),
    ("Play lofi on YouTube", None),
])
def test_clear_screen_requests_go_straight_to_kitty(said, expected):
    assert cu.route(said) == expected
