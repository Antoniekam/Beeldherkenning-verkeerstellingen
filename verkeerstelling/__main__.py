import sys

if "--verwerk" in sys.argv[1:-1]:
    # Eén video verwerken als los proces naast een ander (zie tegelijk.py); het venster wordt dan niet geladen.
    from .tegelijk import child
    sys.exit(child(sys.argv[sys.argv.index("--verwerk") + 1]))

from .gui.main import main

main()
