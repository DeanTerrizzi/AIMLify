---
id: sandboxes-durability
title: Sandboxes, Permissions and Durable Execution
summary: Let agents act without letting them wreck anything, and let long runs survive failures. Isolation for agent-written code, permission models and approvals, secrets, checkpointing, retries, idempotency and compensating actions.
minutes: 22
xp: 85
tags: agents, security, sandboxing, durable execution, reliability
added: 0.5.0
---

Agents that run code, edit files and call APIs are powerful, and every one of those abilities can go wrong, whether by honest mistake or by injection. Agents that run for minutes or hours also hit timeouts, crashes and rate limits along the way. This lesson covers both halves of operating agents safely: **containing** what they can do, and **surviving** when things fail.

## Sandboxing agent code

Never run model-written code directly on your servers or laptop with full permissions. Put it in a **sandbox**:

- **Containers** isolate files and processes, and are lightweight, but share the host's kernel, so a kernel exploit can escape.
- **MicroVMs** run a minimal virtual machine per task: stronger isolation, still fast to start. They're common for hosted code-execution features.
- **WebAssembly runtimes** run code inside a strictly limited virtual machine. The Python in this app runs that way, in your browser or device, with no access to your files.

Whatever the technology, set **resource limits** (CPU, memory, disk, wall-clock time), give it a **throwaway filesystem**, and **control the network**: no access by default, then allow only the domains the task needs, such as a package registry. Network control is what stops a hijacked agent from sending data out.

## Permissions and approvals

A practical permission model has three levels for each tool or action, often scoped by path or domain:

- **Allow**: safe and reversible, such as reading files in the project or running the tests.
- **Ask**: consequential, such as installing packages, pushing code, sending messages or spending money. Show the user *exactly* what will happen.
- **Deny**: never, such as deleting outside the workspace or reading the secrets folder.

Approval prompts cost attention. If users see too many, they click "yes" without reading. Make the safe path need no approval, and save prompts for what genuinely matters.

**Secrets** deserve special care. Keep credentials out of the model's context entirely. Give the sandbox short-lived, narrowly scoped tokens, and have the harness, not the model, attach credentials to outgoing requests.

## Durable execution

A two-hour agent run will meet failures: a provider outage, a crashed worker, a deploy that restarts the machine. Starting over wastes time and money, and can repeat side effects such as charging a card twice. **Durable execution** lets a run resume where it left off.

- **Checkpoint**: record the result of every completed step in a durable journal (a database or log). After a crash, **replay** the run: completed steps return their recorded results instead of running again, so the run continues from the first incomplete step. Workflow engines built on this idea are popular for long-running agents.
- **Retry with exponential backoff**: wait 1, 2, 4, 8… seconds between attempts, with some random jitter so many clients don't retry in lockstep. Only retry errors that might go away (timeouts, rate limits), not ones that won't (invalid arguments).
- **Idempotency**: send a unique **idempotency key** with every side-effecting request, so that if a retry repeats a request that actually succeeded, the server recognises it and doesn't act twice.
- **Compensating actions**: some steps can't be undone by not doing them, so pair them with an explicit undo. Cancel the hotel if the flight booking fails. A sequence of steps with compensations is called a *saga*.

:::callout warning Agents and irreversible actions
Deleting data, sending messages, spending money and deploying to production can't be taken back by a retry or a rollback. Put them behind approvals, make them idempotent, log them in detail, and test the failure paths, not just the happy path.
:::

:::exercise
id: agents-durable-steps
title: A durable step journal with retries
--- prompt
Write a class `DurableRun(journal)`, where `journal` is a dict that survives crashes (think of it as a database table):

- `step(name, fn)` returns `journal[name]` if that step already completed. Otherwise it calls `fn()`, stores the result in `journal[name]`, and returns it. If `fn` raises, nothing is stored and the exception propagates.

Then write `retry(fn, attempts, base_delay, sleep)`, which calls `fn()` up to `attempts` times. If a call raises, it calls `sleep(base_delay * 2 ** k)` before the next attempt, where k is 0 after the first failure, 1 after the second, and so on. Return the first successful result; if every attempt fails, re-raise the last exception (without sleeping after the final failure).
--- starter
class DurableRun:
    def __init__(self, journal):
        self.journal = journal

    def step(self, name, fn):
        return fn()


def retry(fn, attempts, base_delay, sleep):
    return fn()
--- solution
class DurableRun:
    def __init__(self, journal):
        self.journal = journal

    def step(self, name, fn):
        if name in self.journal:
            return self.journal[name]
        result = fn()
        self.journal[name] = result
        return result


def retry(fn, attempts, base_delay, sleep):
    for k in range(attempts):
        try:
            return fn()
        except Exception:
            if k == attempts - 1:
                raise
            sleep(base_delay * 2 ** k)
--- tests
charges = []
def charge_card():
    charges.append("charged")
    return "receipt-17"
journal = {}
run = DurableRun(journal)
assert run.step("search", lambda: "3 flights") == "3 flights"
assert run.step("charge", charge_card) == "receipt-17"
crashed = False
try:
    run.step("email", lambda: 1 / 0)
except ZeroDivisionError:
    crashed = True
assert crashed and "email" not in journal, "A failed step must not be recorded"
replay = DurableRun(journal)
assert replay.step("charge", charge_card) == "receipt-17" and charges == ["charged"], "On replay, a completed step returns its recorded result and must not run again"
assert replay.step("email", lambda: "sent") == "sent", "The first incomplete step runs on replay"
calls, waits = [], []
def flaky():
    calls.append(1)
    if len(calls) < 3:
        raise TimeoutError("busy")
    return "ok"
assert retry(flaky, attempts=5, base_delay=0.5, sleep=waits.append) == "ok"
assert waits == [0.5, 1.0], f"Back off 0.5 then 1.0 seconds, got {waits}"
waits.clear()
def always_fails():
    raise ConnectionError("down")
try:
    retry(always_fails, attempts=3, base_delay=1, sleep=waits.append)
    raised = False
except ConnectionError:
    raised = True
assert raised and waits == [1, 2], f"Re-raise after the last attempt, without a final sleep (waits {waits})"
--- hint
In `step`, check the journal first; store the result only after `fn()` returns. In `retry`, loop `for k in range(attempts)`, `return fn()` inside `try`, and in the `except` either re-raise on the last attempt or `sleep(base_delay * 2 ** k)`.
:::

:::quiz
Q: Why are containers alone a weaker sandbox than microVMs for untrusted code?
+ They share the host's kernel, which may have a flaw
- Containers can't limit memory, so one program can use all of the host's
- Containers are slower to start
- Containers can't run Python
E: An exploit in that kernel can escape the container. MicroVMs put a full virtualisation boundary between the code and the host.

Q: A payment request times out, and your agent retries it. What prevents the customer from being charged twice?
+ An idempotency key sent with both requests
- A longer timeout
- Exponential backoff
- Asking the model whether it already paid
E: The server sees the same key, recognises the repeat, and returns the original result.

Q: With exponential backoff and a base delay of 1 second, how many seconds does the harness wait before the fourth attempt?
= 4
E: It waits 1 s after the first failure, 2 s after the second and 4 s after the third, before the fourth attempt.

Q: Users are shown an approval prompt for every file the agent reads. What's the likely result?
+ They start clicking "yes" without reading
- Much better security, as a person checks every step
- The agent becomes more accurate with each approval
- Nothing changes
E: This is called approval fatigue, and it covers the risky actions too. Approvals work only when they're rare and meaningful. Allow safe actions and ask only about consequential ones.
:::
