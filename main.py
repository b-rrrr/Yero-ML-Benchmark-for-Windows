import faulthandler
import importlib.util
import os
import subprocess
import sys

faulthandler.enable()

REQUIRED_GUI_MODULES = (
    "customtkinter",
    "ijson",
    "torch",
    "torchvision",
)
FALLBACK_PYTHON = r"C:\ProgramData\anaconda3\python.exe"


def _missing_modules():
    missing = []
    for module_name in REQUIRED_GUI_MODULES:
        if importlib.util.find_spec(module_name) is None:
            missing.append(module_name)
    return missing


def _check_tk_runtime():
    try:
        import tkinter as tk

        root = tk.Tk()
        root.withdraw()
        root.destroy()
        return None
    except Exception as exc:
        return str(exc)


def _try_relaunch_with_fallback_python():
    if os.environ.get("YERO_RELAUNCHED") == "1":
        return None
    if not os.path.exists(FALLBACK_PYTHON):
        return None
    if os.path.abspath(sys.executable) == os.path.abspath(FALLBACK_PYTHON):
        return None

    env = os.environ.copy()
    env["YERO_RELAUNCHED"] = "1"
    print(f"Relaunching with fallback interpreter: {FALLBACK_PYTHON}")
    return subprocess.call([FALLBACK_PYTHON, *sys.argv], env=env)


def main():
    missing = _missing_modules()
    if missing:
        relaunch_code = _try_relaunch_with_fallback_python()
        if relaunch_code is not None:
            return relaunch_code
        print("Cannot start GUI because required Python packages are missing.")
        print(f"Missing: {', '.join(missing)}")
        print("Install dependencies with:")
        print("  pip install -r requirements.windows.txt")
        return 0

    tk_error = _check_tk_runtime()
    if tk_error is not None:
        relaunch_code = _try_relaunch_with_fallback_python()
        if relaunch_code is not None:
            return relaunch_code
        print("Cannot start GUI because Tk is not available in this Python runtime.")
        print(tk_error)
        print("Use a Python installation with Tk support or reinstall Python with Tcl/Tk.")
        return 0

    try:
        from gui.app import App

        app = App()
        app.mainloop()
    except Exception as exc:
        print(f"GUI startup failed: {exc.__class__.__name__}: {exc}")
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
