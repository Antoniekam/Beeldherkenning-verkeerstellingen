# PyInstaller-recept: bouwt dist/Verkeerstelling/Verkeerstelling.exe met de modellen erbij.
from PyInstaller.utils.hooks import collect_dynamic_libs

a = Analysis(
    ["../run_app.py"],
    pathex=[".."],
    binaries=collect_dynamic_libs("onnxruntime"),
    # Alle databestanden van het pakket (categoriemodel, klassenlaag, samenvoegmodel, klok-tekens). Met een
    # patroon, zodat een nieuw bestand niet vergeten kan worden (v1.2.0 miste klassen_model.npz).
    datas=[("../verkeerstelling/*.npz", "verkeerstelling"), ("../verkeerstelling/*.json", "verkeerstelling"),
           ("../build_models/*.onnx", "models")],
    hiddenimports=[],
    excludes=["torch", "matplotlib", "tkinter", "PySide6.QtWebEngineCore", "PySide6.QtQml", "PySide6.QtQuick",
              "PySide6.Qt3DCore", "PySide6.QtMultimedia", "PySide6.QtPdf", "PySide6.QtCharts"],
)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="Verkeerstelling", console=False)
coll = COLLECT(exe, a.binaries, a.datas, name="Verkeerstelling")
