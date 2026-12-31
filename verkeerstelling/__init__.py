"""Verkeerstelling: voertuigen tellen op camerabeelden."""
from pathlib import Path


def versie() -> str:
    """Versienummer van het geïnstalleerde programma, zoals '1.9.3'. De bouwstraat zet het in versie.txt; uit de
    broncode gedraaid is er geen nummer."""
    try:
        return (Path(__file__).resolve().parent / "versie.txt").read_text(encoding="utf-8").strip().lstrip("v") or "ontwikkelversie"
    except OSError:
        return "ontwikkelversie"
