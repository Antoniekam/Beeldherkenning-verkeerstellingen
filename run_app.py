import sys

if "--verwerk" in sys.argv[1:-1]:
    # Eén video verwerken als los proces naast een ander (zie tegelijk.py); het venster wordt dan niet geladen.
    from verkeerstelling.tegelijk import child
    sys.exit(child(sys.argv[sys.argv.index("--verwerk") + 1]))

from verkeerstelling.gui.main import main

if __name__ == "__main__":
    main()
