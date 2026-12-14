# PyInstaller-recept: bouwt dist/Verkeerstelling/Verkeerstelling.exe met de modellen erbij.
from PyInstaller.utils.hooks import collect_dynamic_libs

a = Analysis(
    ["../run_app.py"],
    pathex=[".."],
    binaries=collect_dynamic_libs("onnxruntime"),
    datas=[("../verkeerstelling/clip_text.npz", "verkeerstelling"),
           ("../verkeerstelling/voorbeelden_basis.npz", "verkeerstelling"), ("../verkeerstelling/zelfde_voertuig.json", "verkeerstelling"), ("../build_models/*.onnx", "models")],
    hiddenimports=[],
    excludes=["torch", "matplotlib", "tkinter", "PySide6.QtWebEngineCore", "PySide6.QtQml", "PySide6.QtQuick",
              "PySide6.Qt3DCore", "PySide6.QtMultimedia", "PySide6.QtPdf", "PySide6.QtCharts"],
)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="Verkeerstelling", console=False)
coll = COLLECT(exe, a.binaries, a.datas, name="Verkeerstelling")
