"""Launch Web Swing from a folder MediaPipe can actually handle.

MediaPipe's C++ side builds paths as narrow strings. Give it a folder with an
Arabic name and every non-ASCII character becomes '?', the drive letter is lost,
and it calls abort because the directory "does not exist". OneDrive makes it
worse. So the tool itself never runs from the folder it was unzipped into: this
launcher copies the app into an ASCII folder under %LOCALAPPDATA%, keeps the
Python environment there too, and runs the staged copy.

His folder keeps working exactly as it is, and editing webswing.py there still
changes what runs, because the copy happens on every launch.

Plain standard library on purpose: this has to run before anything is installed.
"""

import os
import shutil
import subprocess
import sys
import tempfile

APP_DIR_NAME = "app"
VENV_DIR_NAME = "venv"
ROOT_DIR_NAME = "WebSwing"

# what gets copied into the staging folder on every launch
STAGE_ITEMS = ("webswing.py", "models", "assets", "requirements.txt")

PROGRAMDATA_FALLBACK = r"C:\ProgramData"


def is_ascii_path(path) -> bool:
    """True when every character is plain ASCII, which is all MediaPipe can take."""
    try:
        text = os.fspath(path)
    except TypeError:
        return False
    return all(ord(char) < 128 for char in str(text))


def _candidate_roots(environ=None):
    environ = os.environ if environ is None else environ
    roots = []
    local = environ.get("LOCALAPPDATA")
    if local:
        roots.append(os.path.join(local, ROOT_DIR_NAME))
    programdata = environ.get("PROGRAMDATA")
    if not programdata and os.name == "nt":
        programdata = PROGRAMDATA_FALLBACK
    if programdata:
        roots.append(os.path.join(programdata, ROOT_DIR_NAME))
    roots.append(os.path.join(environ.get("TEMP") or tempfile.gettempdir(),
                              ROOT_DIR_NAME))
    return roots


def pick_root(environ=None, can_write=None):
    """The first staging folder that is both ASCII-only and writable.

    Returns (root, note). The note is printed, so a future crash log names a path
    we can reason about.
    """
    can_write = can_write or _can_write
    rejected = []
    for root in _candidate_roots(environ):
        if not is_ascii_path(root):
            rejected.append(f"{root} (has non-ASCII characters)")
            continue
        if not can_write(root):
            rejected.append(f"{root} (not writable)")
            continue
        note = ""
        if rejected:
            note = "fell back to this folder because " + "; ".join(rejected)
        return root, note
    raise RuntimeError("no usable staging folder: " + "; ".join(rejected))


def _can_write(path: str) -> bool:
    try:
        os.makedirs(path, exist_ok=True)
        probe = os.path.join(path, ".write-test")
        with open(probe, "w", encoding="utf-8") as handle:
            handle.write("ok")
        os.remove(probe)
        return True
    except Exception:
        return False


def stage_app(source_dir: str, root: str) -> list:
    """Copy the app into <root>/app, replacing whatever was there.

    Copied on every launch, so a config edit in his own folder is what runs.
    A missing item in the source is left alone in the staging folder rather than
    deleted, so a partial unzip cannot break a working staging copy.
    """
    source_dir = os.path.abspath(source_dir)
    app_dir = os.path.join(root, APP_DIR_NAME)
    os.makedirs(app_dir, exist_ok=True)
    if not os.path.isfile(os.path.join(source_dir, "webswing.py")):
        raise FileNotFoundError(
            f"webswing.py is not in {source_dir} - unzip the whole folder, "
            "do not move single files out of it")
    copied = []
    for name in STAGE_ITEMS:
        source = os.path.join(source_dir, name)
        target = os.path.join(app_dir, name)
        if os.path.isdir(source):
            shutil.copytree(source, target, dirs_exist_ok=True)
            copied.append(name)
        elif os.path.isfile(source):
            shutil.copy2(source, target)
            copied.append(name)
    return copied


def venv_python(root: str) -> str:
    if os.name == "nt":
        return os.path.join(root, VENV_DIR_NAME, "Scripts", "python.exe")
    return os.path.join(root, VENV_DIR_NAME, "bin", "python")


def ensure_venv(root: str, base_python: str, runner=None) -> str:
    """Create the environment under the staging folder once, then reuse it."""
    runner = runner or subprocess.call
    target = venv_python(root)
    if os.path.isfile(target):
        return target
    venv_dir = os.path.join(root, VENV_DIR_NAME)
    code = runner([base_python, "-m", "venv", venv_dir])
    if code != 0 or not os.path.isfile(target):
        raise RuntimeError(f"could not create the Python environment in {venv_dir}")
    return target


class DepsError(RuntimeError):
    """The packages could not be installed."""


def _quiet_run(argv):
    """Run a probe command with its output thrown away: no tracebacks on screen."""
    return subprocess.call(argv, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def venv_imports(python: str, runner=None) -> bool:
    """True when the environment can already import everything the tool needs."""
    runner = runner or _quiet_run
    try:
        return runner([python, "-c", "import cv2, mediapipe, numpy"]) == 0
    except Exception:
        return False


def remove_venv(root: str) -> bool:
    """Delete the environment so the next launch starts clean instead of inheriting it."""
    venv_dir = os.path.join(root, VENV_DIR_NAME)
    if not os.path.isdir(venv_dir):
        return False
    shutil.rmtree(venv_dir, ignore_errors=True)
    return not os.path.isdir(venv_dir)


def ensure_deps(python: str, requirements: str, runner=None,
                on_first_install=None) -> bool:
    """Install the packages into the staging environment if they are missing.

    `on_first_install` is called before pip starts, so the console can say what
    is happening: this is a hundred-plus megabytes on a first run and a silent
    console reads as a crash. pip keeps its own progress output for the same
    reason.
    """
    call = runner or subprocess.call
    # the probe keeps the quiet default: a traceback for a missing package is
    # noise he should never see
    if venv_imports(python, runner):
        return True
    if on_first_install is not None:
        on_first_install()
    code = call([python, "-m", "pip", "install",
                 "--disable-pip-version-check", "-r", requirements])
    if code != 0:
        raise DepsError("installing the Python packages failed - check the internet "
                        "connection and run run.bat again")
    if not venv_imports(python, runner):
        raise DepsError("the packages reported success but cannot be imported")
    return True


def prepare_environment(root: str, base_python: str, requirements: str,
                        runner=None, out=print) -> str:
    """Make the staging environment ready, and never leave a wreck behind.

    A venv that exists but cannot import is a half-built venv from an interrupted
    install. It is removed rather than inherited, because the next run would
    otherwise skip creation and fail at import in a way that looks unrelated.
    """
    python = ensure_venv(root, base_python, runner=runner)
    try:
        ensure_deps(python, requirements, runner=runner,
                    on_first_install=lambda: out(
                        "[webswing] first run: installing the Python packages "
                        "(mediapipe, opencv, numpy). This needs internet and takes "
                        "a few minutes. It happens once."))
    except Exception as exc:
        if remove_venv(root):
            raise RuntimeError(f"{exc}. The half-built environment was removed, so "
                               "running run.bat again starts clean.") from None
        raise
    return python


def launch(python: str, script: str, args, cwd: str, runner=None) -> int:
    runner = runner or subprocess.call
    return runner([python, script] + list(args), cwd=cwd)


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    source_dir = os.path.dirname(os.path.abspath(__file__))
    try:
        root, note = pick_root()
    except Exception as exc:
        print(f"[webswing] {exc}", file=sys.stderr)
        print("[webswing] set LOCALAPPDATA to a folder with an English name, or run "
              "this from an English path.", file=sys.stderr)
        return 1
    print(f"[webswing] staging: {root}")
    if note:
        print(f"[webswing] {note}")
    if not is_ascii_path(source_dir):
        print("[webswing] your folder has non-ASCII characters in its path; "
              "MediaPipe cannot read those, which is why the app runs from the "
              "staging folder above. Keep using this folder and run.bat as normal.")
    try:
        copied = stage_app(source_dir, root)
    except Exception as exc:
        print(f"[webswing] {exc}", file=sys.stderr)
        return 1
    print(f"[webswing] staged: {', '.join(copied)}")
    try:
        python = prepare_environment(
            root, sys.executable,
            os.path.join(root, APP_DIR_NAME, "requirements.txt"),
            out=lambda line: print(line, flush=True))
    except Exception as exc:
        print(f"[webswing] {exc}", file=sys.stderr)
        return 1
    app_dir = os.path.join(root, APP_DIR_NAME)
    return launch(python, os.path.join(app_dir, "webswing.py"), argv, app_dir)


if __name__ == "__main__":
    sys.exit(main())
