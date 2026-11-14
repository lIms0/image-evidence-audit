"""Small command-line dispatcher for the paper's existing modules."""

import runpy
import sys


def dispatch(commands):
    if len(sys.argv) < 2 or sys.argv[1] in ("--help", "-h"):
        print("Usage: python " + sys.argv[0] + " <command> [module arguments]")
        print("Commands:")
        for command, module in commands.items():
            print(f"  {command:20} {module}")
        return
    command = sys.argv[1]
    if command not in commands:
        raise SystemExit(f"Unknown command: {command}. Use --help to list commands.")
    module_name = commands[command]
    sys.argv = [module_name] + sys.argv[2:]
    runpy.run_module(module_name, run_name="__main__")
