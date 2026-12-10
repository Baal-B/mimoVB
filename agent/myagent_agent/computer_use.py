"""Computer use: hands real screen-control tasks to the Kitty agent.

OFF by default. Turn it on with the environment variable MYAGENT_COMPUTER_USE=1
(Windows only). When it is on, MyAgent's chat agent gets ONE extra tool:

    computer_task(goal)   e.g. "open Paint and draw a red heart"

Kitty (agent/computer_use/) then does the work with its own
Plan -> Act -> Check loop: it reads the screen through Windows UI Automation,
clicks, types, draws, uses the browser and files, and checks its result.
This is a hand-off from MyAgent's chat agent to a specialised agent.

What this bridge adds on top of Kitty:
  * Kitty runs in ONE background thread (Windows UI Automation and the browser
    must always be used from the same thread), so MyAgent never freezes.
  * Every Kitty step appears in MyAgent's step list (agent.step events).
  * Kitty's "Should I go ahead?" questions use MyAgent's confirmation cards
    (agent.confirm + ConfirmationBroker), with the same timeout.
  * MyAgent's Stop button stops Kitty at its next step.

This file only builds plain event dicts (same shape as events.py) and talks
to the broker through its ask()/answer() methods, so it can be tested alone.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import os
import queue
import re
import sys
import threading
from pathlib import Path
from typing import Any, Awaitable, Callable

ENV_FLAG = "MYAGENT_COMPUTER_USE"
KITTY_DIR = Path(__file__).resolve().parents[1] / "computer_use"

Emit = Callable[[dict], Awaitable[None]]
# runner(goal, speak, confirm, on_step) and cancel(): see _kitty_runner()
RunnerFactory = Callable[[], tuple[Callable[..., None], Callable[[], None]]]

PROMPT = """You also have the tool computer_task. It controls this computer's screen like a
person would: it can work INSIDE apps (type in Notepad, use the Calculator, draw in Paint,
prepare a Gmail message), click buttons, find and create files, change the volume and browse
websites step by step. Use it when the user asks for something that needs real screen control
and none of your other tools can do it. Pass the user's request as goal, in their own words.
It asks the user before risky steps by itself. When it returns, tell the user ONLY what its
result says: never add details it did not report (colours, numbers, results).
Earlier replies in the conversation were made with tools. Each NEW request that needs the
screen (an app, the Calculator, Paint, Notepad...) needs a NEW tool call, even if a similar one
was done before. Never write results yourself and never write actions in brackets like
"[Paint opens]": only a tool can do things.
Kitty is the name of the helper behind computer_task, never a person to phone."""

# Kitty's own words when a task did not succeed
FAILURE_PHRASES = ("i seem to be stuck", "i couldn't", "i reached my step limit",
                   "i won't do that", "i stopped", "i can't reach", "took too long",
                   "something went wrong", "i didn't catch", "i kept trying", "sorry, that didn't work",
                   "please check it")


# ---------------------------------------------------------------- honesty guard
# A real test: "close Paint and don't save" -> MyAgent's chat model called NO
# tool and answered "Paint has been closed." (Paint was still open.) Its prompt
# already forbids that, so this check is done in code instead.
_ASKS_ACTION = re.compile(
    r"\b(close|open|draw|type|write|send|delete|remove|save|create|click|launch|start|"
    r"calculate|set|change|move|play|fill|turn|mute|search|find|rename|copy|paste|go|look|"
    r"ferme|ouvre|dessine|envoie|supprime|enregistre)\b", re.IGNORECASE)
_CLAIMS_DONE = re.compile(
    r"\b(closed|opened|drawn|drew|typed|written|wrote|sent|deleted|removed|saved|created|"
    r"clicked|launched|started|calculated|changed|moved|played|filled|turned|muted|"
    r"renamed|copied|pasted|fermé|ouvert|dessiné|envoyé|supprimé|enregistré)\b|"
    r"\b(i'?ve|i have|has been|have been|is now|successfully|all done|done!)\b|"
    # "Opening YouTube in Microsoft Edge..." (a real reply: nothing was opened)
    r"^\W*(?:i'?m\s+|i am\s+|now\s+)?(opening|closing|typing|drawing|launching|starting|"
    r"calculating|sending|playing|writing|creating|deleting|saving)\b|"
    # "...Because they make up everything. Now, opening YouTube..." (nothing was opened)
    r"\b(?:now,?\s+|i'?m\s+|i am\s+)(opening|closing|launching|starting|playing|typing|"
    r"drawing|sending)\b|\b(opening|launching|playing)\b[^.!?\n]{0,40}(\.\.\.|…|\bnow\b)",
    re.IGNORECASE)

CLAIM_NUDGE = ("You did not call any tool, so NOTHING has been done yet. Do not say it is done, "
               "and do not write results yourself. Call the right tool now (computer_task for "
               "anything on the screen, such as using the Calculator or closing an app). "
               "'Kitty' is the helper behind computer_task, not a person to phone. "
               "If no tool can do it, say honestly that you can't.")
CLAIM_FALLBACK = ("Sorry, I haven't actually done that: I didn't use any of my tools. "
                  "Could you ask me again?")


# A real test: "Calculate 1 plus 2 using the calculator" -> no tool, and the answer
# "[calculator result] 1 + 2 = 3." (a made-up tool tag, and no "done" word to catch).
_NAMES_APP = re.compile(
    r"\b(calculator|calculatrice|calc|paint|notepad|bloc-?notes|word|excel|explorer|"
    r"explorateur|file explorer|settings|param[eè]tres|gmail|kitty)\b", re.IGNORECASE)
# Any "[...]" stage direction in a reply, e.g. "[Paint opens]", "[calculator result]".
# MyAgent's own quick commands write "[opened calculator application]" into the
# history, and the chat model copies that style instead of calling a tool.
_FAKE_TOOL_TAG = re.compile(r"\[[^\]\n]{2,80}\]")
_REFUSES = re.compile(r"\b(can'?t|cannot|can not|unable|not able|won'?t|isn'?t open|"
                      r"not open|which|what should|could you)\b", re.IGNORECASE)
# A real test: "Can you call Kitty?" -> "I can't make phone calls..."
_PHONE_TALK = re.compile(r"\b(phone|calls?|contact|number|message)\b", re.IGNORECASE)


def claims_unbacked_action(request: str, answer: str) -> bool:
    """True if the answer pretends something was done on the computer, or misreads
    a request for Kitty. (Called only when NO tool was used in the task.)"""
    request, answer = request or "", answer or ""
    if _FAKE_TOOL_TAG.search(answer):
        return True
    if re.search(r"\bkitty\b", request, re.IGNORECASE) and _PHONE_TALK.search(answer):
        return True
    if not _ASKS_ACTION.search(request):
        return False
    if _CLAIMS_DONE.search(answer):
        return True
    # "...using the calculator / in Paint": that needs the screen, so an answer
    # without a tool is a pretend answer, unless it honestly says it can't.
    return bool(_NAMES_APP.search(request) and not _REFUSES.search(answer))


def clean_history(messages: list[dict]) -> list[dict]:
    """What the chat model sees of earlier turns, minus the "[opened X application]"
    tags MyAgent's quick commands add to its replies (the model learned to write
    those itself instead of calling tools). The saved history is not changed."""
    out = []
    for m in messages:
        if m.get("role") == "assistant" and isinstance(m.get("content"), str):
            text = re.sub(r"\s+", " ", _FAKE_TOOL_TAG.sub("", m["content"])).strip()
            m = {**m, "content": text or "Done."}
        out.append(m)
    return out


# ---------------------------------------------------------------- routing in code
# A real test: after one "Kitty is here, what should she do?" reply, the chat model
# answered EVERY request with that same sentence and never called computer_task.
# A 4B model can't be trusted to pick the tool, so clear screen requests skip it.
_APP_IN_CONTEXT = re.compile(
    r"\b(in|into|on|using|with|the|a|new|open|close|launch|start|my|from)\s+(new\s+)?"
    r"(calculator|calculatrice|calc|paint|notepad|bloc-?notes|word|excel|file explorer|"
    r"explorer|explorateur|settings|param[eè]tres|volume|microsoft edge|edge|google chrome|"
    r"chrome|firefox|opera)\b", re.IGNORECASE)
_TO_KITTY = re.compile(r"^\W*(?:hey\s+|hi\s+|ok(?:ay)?\s+)?kitty\b\W*(.*)$|"
                       r"\b(?:ask|tell|get)\s+kitty\s+to\s+(.*)$", re.IGNORECASE)
_JUST_CALLING = re.compile(r"^\W*(?:can you |could you |please )?(?:call|get|bring|summon|"
                           r"wake( up)?|where'?s|where is|hey|hi)\s+kitty\W*$", re.IGNORECASE)
# "Open Gmail and write a new mail. The subject..." -> the chat model said it can't.
_EMAIL_TASK = re.compile(r"\b(write|send|draft|compose|prepare|new|reply|envoie|écris)\b.{0,40}"
                         r"\b(e-?mails?|mails?|gmail|courriel)\b|\bgmail\b.{0,40}\b(write|send|draft|"
                         r"compose|new)\b", re.IGNORECASE)
_SITE_TASK = re.compile(r"\b(look up|search|find|look for)\b.{1,60}\b(on|in|using)\s+(wikipedia|youtube|"
                        r"google|amazon)\b|\b(go to|open)\s+(the\s+)?(wikipedia|youtube|google|amazon)"
                        r"(\.\w{2,3})?\s+and\s+(look up|search|find|look for)\b", re.IGNORECASE)
KITTY_HELLO = "Kitty's here! What should she do on the computer?"


def route(request: str):
    """('tool', 'computer_task', {'goal': ...}) for a clear screen request,
    ('say', text) when Kitty is only called, or None to let the chat model decide."""
    text = (request or "").strip()
    if _JUST_CALLING.match(text):
        return ("say", KITTY_HELLO)
    m = _TO_KITTY.search(text)
    if m:
        task = (m.group(1) or m.group(2) or "").strip(" .!?,")
        if len(re.findall(r"\w+", task)) >= 2:
            return ("tool", "computer_task", {"goal": task})
        return ("say", KITTY_HELLO)
    if _SITE_TASK.search(text):  # "look up tulips on Wikipedia": Kitty opens the real page
        return ("tool", "computer_task", {"goal": text})
    if _EMAIL_TASK.search(text):  # Kitty drafts it in Gmail (and asks before sending)
        return ("tool", "computer_task", {"goal": text})
    if _ASKS_ACTION.search(text) and _APP_IN_CONTEXT.search(text):
        return ("tool", "computer_task", {"goal": text})
    return None


# ---------------------------------------------------------------- Kitty's own words
# A real test: Kitty said "Okay, I won't do that" and MyAgent's chat model told
# the user "Paint isn't open right now" (it was open). So when computer_task is
# the whole job, Kitty's sentence IS the answer - nobody rephrases it.
_KITTY_SAID = re.compile(r"Kitty said: (.*?)(?:\s*\[Tell the user only.*)?$", re.DOTALL)


def final_answer(tool_name: str, result: str):
    """(answer, ok) to show the user word for word, or None to let the chat model answer."""
    if tool_name != "computer_task":
        return None
    text = str(result)
    m = _KITTY_SAID.search(text)
    if m:
        return m.group(1).strip(), not text.startswith("The computer task did NOT succeed")
    if text.startswith("Error:"):
        return "Sorry, I couldn't use the computer: " + text[len("Error:"):].strip(), False
    return None


def enabled() -> bool:
    """On only when the user switched it on, and only on Windows."""
    flag = os.environ.get(ENV_FLAG, "0").strip().lower() in ("1", "true", "yes", "on")
    return flag and sys.platform == "win32"


def _event(type_: str, **payload: Any) -> dict[str, Any]:
    return {"type": type_, "payload": payload}


def _kitty(state: str) -> dict[str, Any]:
    """Which of Kitty's avatars the UI shows: hi, working, listening, done, stuck, bye."""
    return _event("kitty.state", state=state)


def _step_title(action: dict) -> str:
    """A short label for MyAgent's step list, e.g. 'Kitty: click “Rouge”'."""
    kind = str(action.get("action", "step"))
    for key in ("name", "shape", "text", "query", "url", "folder", "to", "level"):
        if action.get(key) not in (None, ""):
            value = str(action[key])
            value = value if len(value) <= 40 else value[:39] + "…"
            return f"Kitty: {kind.replace('_', ' ')} “{value}”"
    return f"Kitty: {kind.replace('_', ' ')}"


# ---------------------------------------------------------------- the real Kitty
def _kitty_runner():
    """Load Kitty (Windows only). Runs INSIDE the worker thread."""
    try:  # Windows COM must be started in the thread that uses UI Automation
        import pythoncom
        pythoncom.CoInitialize()
    except Exception:
        pass
    if str(KITTY_DIR) not in sys.path:
        sys.path.insert(0, str(KITTY_DIR))
    import brain as kitty  # agent/computer_use/brain.py (not myagent_agent.brain)
    from hands import Elements, Hands

    model = os.environ.get("MYAGENT_COMPUTER_MODEL", "").strip()
    if model:
        kitty.MODEL = model
    eyes = kitty.ScreenVision(model=kitty.MODEL, max_width=1280)
    els, hands = Elements(), Hands()

    def run(goal: str, speak, confirm, on_step) -> None:
        kitty.CANCEL.clear()
        kitty.ON_STEP = on_step
        kitty.run_task(goal, eyes, els, hands, speak, confirm, _myagent_windows())

    return run, kitty.CANCEL.set


def _myagent_windows() -> set[int]:
    """MyAgent's own windows: Kitty must never type into them."""
    handles: set[int] = set()
    try:
        from pywinauto import Desktop
        for w in Desktop(backend="uia").windows(title_re=r"(?i).*myagent.*"):
            handles.add(w.handle)
    except Exception:
        pass
    return handles or {0}


# ---------------------------------------------------------------- one task
class _Job:
    """Callbacks Kitty uses during one task. They run in the worker thread."""

    def __init__(self, cu: "ComputerUse", goal: str, task_id: str | None):
        self.cu, self.goal, self.task_id = cu, goal, task_id
        self.messages: list[str] = []
        self.steps = 0
        self.cancelled = False

    def _post(self, evt: dict) -> None:
        asyncio.run_coroutine_threadsafe(self.cu.emit(evt), self.cu.loop)

    def speak(self, text: str) -> None:
        self.messages.append(str(text))

    def on_step(self, n: int, action: dict, result: str) -> None:
        self.steps += 1
        if self.steps == 1:
            self._post(_kitty("working"))
        if self.task_id is None:
            return  # MyAgent's UI only shows steps of the task it knows about
        failed = str(result).startswith("ERROR")
        note = str(result)
        self._post(_event("agent.step", task_id=self.task_id, step_id=f"kitty.{self.steps}",
                          title=_step_title(action), status="failed" if failed else "done",
                          note=note if len(note) <= 90 else note[:89] + "…"))

    def confirm(self, question: str) -> bool:
        if self.cancelled:
            return False
        fut = asyncio.run_coroutine_threadsafe(self.cu.ask(question), self.cu.loop)
        try:
            return bool(fut.result(timeout=self.cu.confirm_timeout_s + 5))
        except Exception:
            return False

    # Appended to every result: a real test had MyAgent announce "a red heart"
    # when Kitty had only reported "a medium heart" (drawn in black).
    REPORT_RULE = (" [Tell the user only what Kitty reported. Do not add details it did "
                   "not mention, such as colours, numbers or results.]")

    def result(self) -> str:
        last = self.messages[-1] if self.messages else "Done."
        if any(p in last.lower() for p in FAILURE_PHRASES):
            return f"The computer task did NOT succeed. Kitty said: {last}" + self.REPORT_RULE
        return f"Computer task finished ({self.steps} steps). Kitty said: {last}" + self.REPORT_RULE


# ---------------------------------------------------------------- the bridge
class ComputerUse:
    def __init__(self, emit: Emit, broker: Any, confirm_timeout_s: float = 60,
                 runner_factory: RunnerFactory = _kitty_runner):
        self.emit = emit
        self.broker = broker  # MyAgent's ConfirmationBroker
        self.confirm_timeout_s = confirm_timeout_s
        self._factory = runner_factory
        self._jobs: queue.Queue = queue.Queue()
        self._thread: threading.Thread | None = None
        self._cancel: Callable[[], None] | None = None
        self.loop: asyncio.AbstractEventLoop | None = None
        self.task_id: str | None = None
        self.request: str | None = None  # the user's exact words for the current task

    # -- the tool MyAgent's chat agent sees
    def tool_spec(self) -> dict:
        return {
            "name": "computer_task",
            "description": ("Control the computer's screen to do a task inside apps, files or the "
                            "browser, step by step (e.g. 'open Paint and draw a red heart', 'type "
                            "hello in Notepad', 'set the volume to 30%'). Asks the user before "
                            "risky steps."),
            "parameters": {"type": "object",
                           "properties": {"goal": {"type": "string",
                                                   "description": "The user's request, in their words"}},
                           "required": ["goal"]},
            "title": lambda a: "Use the computer: " + str(a.get("goal", ""))[:60],
        }

    def watch(self, emit: Emit) -> Emit:
        """Wrap MyAgent's emit to learn the current task (from agent.plan):
        its id, and the user's exact request."""
        async def watched(evt: dict) -> None:
            if evt.get("type") == "agent.plan":
                payload = evt.get("payload", {})
                self.task_id = payload.get("task_id")
                self.request = (payload.get("goal") or "").strip() or None
            await emit(evt)
        return watched

    async def handle(self, args: dict) -> str:
        goal = str(args.get("goal", "")).strip()
        if not goal:
            raise ValueError("computer_task needs a goal")
        # Give Kitty the USER'S OWN WORDS. The chat model rewrites the request when
        # it calls this tool, and a small model can garble it (a real test:
        # "calculate 1 + 4 in the calculator" became "type 1 plus 3 in Notepad").
        if self.request:
            print(f"computer_task: chat model's goal = {goal!r}")
            goal = self.request
        print(f"computer_task: Kitty's goal = {goal!r}")
        self.loop = asyncio.get_running_loop()
        self._start_thread()
        done: concurrent.futures.Future = concurrent.futures.Future()
        job = _Job(self, goal, self.task_id)
        await self.emit(_kitty("hi"))
        self._jobs.put((job, done))
        try:
            result = await asyncio.wrap_future(done)
        except asyncio.CancelledError:  # MyAgent's Stop button
            job.cancelled = True
            if self._cancel:
                self._cancel()
            await self._emit_quietly(_kitty("bye"))
            raise
        await self._emit_quietly(_kitty("done" if result.startswith("Computer task finished") else "stuck"))
        return result

    async def _emit_quietly(self, evt: dict) -> None:
        try:
            await self.emit(evt)
        except Exception:
            pass

    async def ask(self, question: str) -> bool:
        """Kitty's question, shown as one of MyAgent's confirmation cards."""
        request_id, fut = self.broker.ask()
        await self.emit(_kitty("listening"))
        await self.emit(_event("agent.confirm", request_id=request_id,
                               action="Computer action", details=question))
        await self.emit(_event("agent.status", state="waiting_confirmation", detail=question))
        try:
            return bool(await asyncio.wait_for(fut, timeout=self.confirm_timeout_s))
        except asyncio.TimeoutError:
            self.broker.answer(request_id, False)
            return False
        finally:
            await self.emit(_event("agent.confirm_closed", request_id=request_id))
            await self.emit(_event("agent.status", state="working", detail="Using the computer"))
            await self.emit(_kitty("working"))

    def shutdown(self) -> None:
        if self._thread and self._thread.is_alive():
            if self._cancel:
                self._cancel()
            self._jobs.put(None)

    # -- the worker thread: Kitty lives here for the whole session
    def _start_thread(self) -> None:
        if self._thread is None or not self._thread.is_alive():
            self._thread = threading.Thread(target=self._worker, name="kitty-computer-use",
                                            daemon=True)
            self._thread.start()

    def _worker(self) -> None:
        run, load_error = None, None
        try:
            run, self._cancel = self._factory()
        except Exception as exc:  # e.g. missing packages: report it, don't crash MyAgent
            load_error = exc
        while True:
            item = self._jobs.get()
            if item is None:
                return
            job, done = item
            if done.cancelled():
                continue
            if run is None:
                done.set_result(f"Error: computer use could not start ({load_error!r}). "
                                "Install agent/requirements-computer.txt.")
                continue
            try:
                run(job.goal, job.speak, job.confirm, job.on_step)
                if not done.cancelled():
                    done.set_result(job.result())
            except Exception as exc:
                if not done.cancelled():
                    done.set_result(f"Error: the computer task crashed ({exc!r}).")
