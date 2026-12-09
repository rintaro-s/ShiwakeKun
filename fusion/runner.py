# Helper used from Fusion: reload every module in dependency order.
import importlib
import sys

ORDER = ['sorter_lib', 'layout', 'part_main', 'part_separator', 'part_lane', 'part_drive']


def reload_all(names=None):
    mods = {}
    for name in (names or ORDER):
        if name in sys.modules:
            mods[name] = importlib.reload(sys.modules[name])
        else:
            mods[name] = importlib.import_module(name)
    return mods


def inter_volume(a, b):
    import adsk.fusion
    L = sys.modules['sorter_lib']
    a = L.TB.copy(a)
    try:
        L.TB.booleanOperation(a, b, adsk.fusion.BooleanTypes.IntersectionBooleanType)
        return round(a.volume * 1000, 1)
    except Exception:
        return 0.0


def _bb_overlap(a, b, tol=0.0):
    A, B = a.boundingBox, b.boundingBox
    return (A.minPoint.x <= B.maxPoint.x + tol and B.minPoint.x <= A.maxPoint.x + tol and
            A.minPoint.y <= B.maxPoint.y + tol and B.minPoint.y <= A.maxPoint.y + tol and
            A.minPoint.z <= B.maxPoint.z + tol and B.minPoint.z <= A.maxPoint.z + tol)


def clash_report(bodies, skip=(), only=None):
    """Pairs with intersection volume > 0.5 mm3.  only: names that must be in the pair."""
    names = list(bodies)
    skips = [set(s) for s in skip]
    hits = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            if {names[i], names[j]} in skips:
                continue
            if only and names[i] not in only and names[j] not in only:
                continue
            if not _bb_overlap(bodies[names[i]], bodies[names[j]]):
                continue
            v = inter_volume(bodies[names[i]], bodies[names[j]])
            if v > 0.5:
                hits.append((names[i], names[j], v))
    return hits


def all_bodies():
    """{'comp/body': TB copy} for every body in the root's occurrences."""
    import adsk.core, adsk.fusion
    L = sys.modules['sorter_lib']
    out = {}
    for occ in L.design().rootComponent.occurrences:
        for b in occ.component.bRepBodies:
            out[occ.component.name + '/' + b.name] = L.TB.copy(b)
    return out
