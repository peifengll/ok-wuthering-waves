"""Open the PyAppify update manager for this checkout."""

if __name__ == '__main__':
    import os
    import sys
    from pathlib import Path

    os.chdir(Path(__file__).resolve().parent)
    from pyappify.updater_ui import main
    from src.personal_startup import configure_personal_updates

    configure_personal_updates(Path(__file__).resolve().parent)
    sys.exit(main(['--repo', str(Path(__file__).resolve().parent), *sys.argv[1:]]))
