"""PyInstaller entry point (absolute import so the frozen app finds the package)."""
import sys

if __name__ == "__main__":
    if "--selftest" in sys.argv:
        from x32automix.selftest import run

        sys.exit(run())
    from x32automix.gui import main

    main()
