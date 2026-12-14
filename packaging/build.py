"""Build the desktop app with PyInstaller (run from the repo root): python packaging/build.py"""
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

root = Path(__file__).resolve().parent.parent
ico = root / "packaging" / "icon.ico"
png = root / "src" / "x32automix" / "icon.png"
args = [
    sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean", "--windowed",
    "--name", "X32AutoMix",
    "--paths", str(root / "src"),
    "--collect-submodules", "x32automix",
    "--add-data", f"{png}{os.pathsep}x32automix",
    *[x for m in ("yt_dlp", "yt_dlp_ejs", "av") if importlib.util.find_spec(m) for x in ("--collect-all", m)],
    "--exclude-module", "matplotlib", "--exclude-module", "PIL", "--exclude-module", "pytest",
    "--exclude-module", "tkinter",
    "--exclude-module", "PySide6.QtWebEngineCore", "--exclude-module", "PySide6.QtWebEngineWidgets",
    "--exclude-module", "PySide6.QtWebEngineQuick", "--exclude-module", "PySide6.QtPdf",
    "--exclude-module", "PySide6.QtQuick", "--exclude-module", "PySide6.QtQml",
    "--exclude-module", "PySide6.QtMultimedia", "--exclude-module", "PySide6.QtNetwork",
    "--exclude-module", "PySide6.QtSql", "--exclude-module", "PySide6.QtOpenGL",
    "--exclude-module", "PySide6.Qt3DCore", "--exclude-module", "PySide6.QtCharts",
    "--distpath", str(root / "dist"), "--workpath", str(root / "build"), "--specpath", str(root / "build"),
]
# JS runtime for YouTube (yt-dlp needs one to solve YouTube's challenges); CI downloads it here
deno = root / "packaging" / "bin" / ("deno.exe" if sys.platform.startswith("win") else "deno")
if deno.is_file():
    args += ["--add-binary", f"{deno}{os.pathsep}."]
if ico.is_file() and sys.platform.startswith("win"):
    args += ["--icon", str(ico)]
if sys.platform == "darwin":
    args += ["--osx-bundle-identifier", "io.github.x32automix"]
args.append(str(root / "packaging" / "launcher.py"))
subprocess.check_call(args)
