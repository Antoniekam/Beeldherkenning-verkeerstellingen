# PyInstaller-recept: bouwt dist/Verkeerstelling/Verkeerstelling.exe met de modellen erbij.
import os

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs

a = Analysis(
    ["../run_app.py"],
    pathex=[".."],
    binaries=collect_dynamic_libs("onnxruntime"),
    # Alle databestanden van het pakket (categoriemodel, klassenlaag, samenvoegmodel, klok-tekens). Met een
    # patroon, zodat een nieuw bestand niet vergeten kan worden (v1.2.0 miste klassen_model.npz).
    datas=[("../verkeerstelling/*.npz", "verkeerstelling"), ("../verkeerstelling/*.json", "verkeerstelling"),
           ("../verkeerstelling/gui/middelen/*", "verkeerstelling/gui/middelen"),     # lettertype en pijltjes
           # Versienummer voor in de titelbalk; de bouwstraat schrijft dit bestand vlak voor het bouwen.
           *([("../verkeerstelling/versie.txt", "verkeerstelling")] if os.path.exists(os.path.join(SPECPATH, "../verkeerstelling/versie.txt")) else []),
           ("../build_models/*.onnx", "models"),
           *collect_data_files("imageio_ffmpeg", subdir="binaries"),      # ffmpeg.exe, voor de controlevideo
           # Bijtrainen (tabblad 4. Leren): het startbestand en de broncode die de trainingsomgeving nodig heeft.
           ("../tools/leerkring/Bijtrainen.bat", "leerkring"),
           ("../tools/leerkring/*.py", "leerkring/bron/tools/leerkring"),
           ("../tools/export_*.py", "leerkring/bron/tools"),
           ("../tools/meten/klassen/train.py", "leerkring/bron/tools/meten/klassen"),
           ("../tools/meten/klassen/beeldlaag*.npz", "leerkring/bron/tools/meten/klassen"),
           ("../verkeerstelling/*.py", "leerkring/bron/verkeerstelling"),
           ("../verkeerstelling/*.npz", "leerkring/bron/verkeerstelling"),
           ("../verkeerstelling/*.json", "leerkring/bron/verkeerstelling")],
    hiddenimports=["imageio_ffmpeg", "imageio_ffmpeg.binaries"],
    excludes=["torch", "matplotlib", "tkinter", "PySide6.QtWebEngineCore", "PySide6.QtQml", "PySide6.QtQuick",
              "PySide6.Qt3DCore", "PySide6.QtMultimedia", "PySide6.QtPdf", "PySide6.QtCharts"],
)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="Verkeerstelling", console=False,
          icon="verkeerstelling.ico")
coll = COLLECT(exe, a.binaries, a.datas, name="Verkeerstelling")
