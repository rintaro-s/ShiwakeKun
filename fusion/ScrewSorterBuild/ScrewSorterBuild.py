# Fusion script entry: Utilities > Scripts and Add-Ins > "+" > pick this folder.
# Rebuilds the whole sorter in the active (direct modelling) design and exports
# STL / F3D / STEP into the screw-sorter folder.  Edit ../layout.py to tune.
import os
import sys
import traceback
import adsk.core, adsk.fusion

HERE = os.path.dirname(os.path.abspath(__file__))
LIB = os.path.dirname(HERE)
if LIB not in sys.path:
    sys.path.insert(0, LIB)


def run(_context):
    app = adsk.core.Application.get()
    try:
        des = adsk.fusion.Design.cast(app.activeProduct)
        des.designType = adsk.fusion.DesignTypes.DirectDesignType
        import runner
        mods = runner.reload_all()
        mods['part_main'].build()
        mods['part_separator'].build()
        mods['part_lane'].build()
        mods['part_drive'].build()
        import importlib, export_parts
        importlib.reload(export_parts)
        export_parts.export_all(os.path.dirname(LIB))
        app.activeViewport.fit()
        app.userInterface.messageBox('Screw sorter rebuilt and exported.')
    except Exception:
        app.userInterface.messageBox(traceback.format_exc())
