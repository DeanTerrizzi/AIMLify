"""An agent harness, built from scratch: tools, parsing, the loop, a guard for sensitive calls, and evaluation."""
from .evals import build, failure, pass_at_k, pass_hat_k, run_episode, summarise
from .guard import Guard
from .loop import Config, Trace, run_agent, system_prompt
from .model import NOISE, MockLLM
from .parse import ParseError, extract, parse_action, repair
from .shop import SENSITIVE, TOOLS, Shop, ToolError
from .tasks import TASKS, History, Task
from .tools import Registry, schema_for
