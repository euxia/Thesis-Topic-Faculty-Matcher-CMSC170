"""Launch with: python -m src.app"""

import sys


def main():
    try:
        import tkinter as tk
        from .gui import MatcherApp
    except ImportError as exc:
        print(f"Cannot start desktop app: {exc}. Install requirements and ensure Python includes Tcl/Tk.", file=sys.stderr)
        return 1
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        print(f"Cannot open a desktop window: {exc}", file=sys.stderr)
        return 1
    MatcherApp(root)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
