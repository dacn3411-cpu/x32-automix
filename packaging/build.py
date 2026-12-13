"""Build the desktop app with PyInstaller (run from the repo root): python packaging/build.py"""
import subprocess
import sys
from pathlib import Path

root = Path(__file__).resolve().parent.parent
args = [
    sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean", "--windowed",
    "--name", "X32AutoMix",
    "--paths", str(root / "src"),
    "--collect-submodules", "x32automix",
    "--exclude-module", "matplotlib", "--exclude-module", "PIL", "--exclude-module", "pytest",
    "--distpath", str(root / "dist"), "--workpath", str(root / "build"), "--specpath", str(root / "build"),
]
if sys.platform == "darwin":
    args += ["--osx-bundle-identifier", "io.github.x32automix"]
args.append(str(root / "packaging" / "launcher.py"))
subprocess.check_call(args)
