"""Console printing helpers so every step of the agent pipeline is visible.

All output is plain ASCII + ANSI colors (works in Windows Terminal / VS Code).
"""
import os
import sys

# Enable ANSI escape processing on Windows consoles
os.system("")
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

RESET = "\033[0m"
BOLD = "\033[1m"
DIM = "\033[2m"

AGENT_COLORS = {
    "ORCHESTRATOR": "\033[96m",   # cyan
    "ROUTER": "\033[95m",         # magenta
    "BILLING": "\033[93m",        # yellow
    "TECHNICAL": "\033[94m",      # blue
    "ACCOUNT": "\033[92m",        # green
    "CRITIC": "\033[91m",         # red
    "POLICY-GATE": "\033[35m",    # purple
    "ACTIONS": "\033[36m",        # teal
    "SETUP": "\033[90m",          # grey
    "HUMAN": "\033[97m",          # white
}


def _c(color: str, text: str) -> str:
    return f"{color}{text}{RESET}"


def banner(title: str) -> None:
    line = "=" * 78
    print(f"\n{BOLD}{line}\n  {title}\n{line}{RESET}")


def sub_banner(title: str) -> None:
    print(f"\n{BOLD}--- {title} {'-' * max(1, 70 - len(title))}{RESET}")


def step(agent: str, message: str) -> None:
    color = AGENT_COLORS.get(agent, "")
    print(f"{_c(color, f'[{agent}]')} {message}")


def detail(agent: str, message: str, max_len: int = 400) -> None:
    """Indented, dimmed detail line (tool results, reasoning...)."""
    color = AGENT_COLORS.get(agent, "")
    text = message if len(message) <= max_len else message[:max_len] + " ...<truncated>"
    for line in text.splitlines():
        print(f"{_c(color, f'[{agent}]')} {DIM}    {line}{RESET}")


def tool_call(agent: str, tool_name: str, args: dict) -> None:
    color = AGENT_COLORS.get(agent, "")
    arg_str = ", ".join(f"{k}={v!r}" for k, v in args.items())
    print(f"{_c(color, f'[{agent}]')} -> tool call: {BOLD}{tool_name}{RESET}({arg_str})")


def ok(message: str) -> None:
    print(f"\033[92m[OK]{RESET} {message}")


def warn(message: str) -> None:
    print(f"\033[93m[!]{RESET} {message}")


def fail(message: str) -> None:
    print(f"\033[91m[X]{RESET} {message}")


def checklist_line(label: str, passed: bool) -> str:
    mark = "\033[92mPASS\033[0m" if passed else "\033[91mFAIL\033[0m"
    return f"{label}: {mark}"
