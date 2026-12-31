import sys

if "--verwerk-rij" in sys.argv[1:-2]:
    # Werkproces voor een rij video's naast een ander (zie tegelijk.py); het venster wordt dan niet geladen.
    from verkeerstelling.tegelijk import child_rij
    k = sys.argv.index("--verwerk-rij")
    sys.exit(child_rij(sys.argv[k + 1], sys.argv[k + 2]))
if "--verwerk" in sys.argv[1:-1]:
    # Eén losse video verwerken zonder venster; de bouwstraat test hiermee het gebouwde programma.
    from verkeerstelling.tegelijk import child
    sys.exit(child(sys.argv[sys.argv.index("--verwerk") + 1]))

from verkeerstelling.gui.main import main

if __name__ == "__main__":
    main()
