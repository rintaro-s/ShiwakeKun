# Screw sorter (M x Length) - Fusion helper library
# All public functions take millimetres; Fusion internally uses cm.
import math
import adsk.core, adsk.fusion

app = adsk.core.Application.get()
TB = adsk.fusion.TemporaryBRepManager.get()
CM = 0.1  # mm -> cm


def P(x, y, z):
    return adsk.core.Point3D.create(x * CM, y * CM, z * CM)


def V(x, y, z):
    return adsk.core.Vector3D.create(x, y, z)


def design():
    return adsk.fusion.Design.cast(app.activeProduct)


def box(x0, y0, z0, x1, y1, z1):
    """Axis aligned box from two corners (mm)."""
    xa, xb = sorted((x0, x1)); ya, yb = sorted((y0, y1)); za, zb = sorted((z0, z1))
    obb = adsk.core.OrientedBoundingBox3D.create(
        P((xa + xb) / 2, (ya + yb) / 2, (za + zb) / 2), V(1, 0, 0), V(0, 1, 0),
        (xb - xa) * CM, (yb - ya) * CM, (zb - za) * CM)
    return TB.createBox(obb)


def obox(cx, cy, cz, lx, ly, lz, ldir=(1, 0, 0), wdir=(0, 1, 0)):
    """Oriented box: centre, sizes along ldir / wdir / (ldir x wdir)."""
    a = V(*ldir); a.normalize(); b = V(*wdir); b.normalize()
    obb = adsk.core.OrientedBoundingBox3D.create(P(cx, cy, cz), a, b, lx * CM, ly * CM, lz * CM)
    return TB.createBox(obb)


def cyl(p0, p1, r, r1=None):
    return TB.createCylinderOrCone(P(*p0), r * CM, P(*p1), (r if r1 is None else r1) * CM)


def prism(pts, axis, a0, a1):
    """Extrude a 2D polygon.  axis='x'|'y'|'z'; pts are (u,v) in the other two
    axes in order (y,z) for x, (x,z) for y, (x,y) for z.  a0..a1 extrusion range."""
    def p3(u, v, w):
        if axis == 'x':
            return P(w, u, v)
        if axis == 'y':
            return P(u, w, v)
        return P(u, v, w)
    curves = []
    n = len(pts)
    for i in range(n):
        u0, v0 = pts[i]; u1, v1 = pts[(i + 1) % n]
        curves.append(adsk.core.Line3D.create(p3(u0, v0, a0), p3(u1, v1, a0)))
    wire, _ = TB.createWireFromCurves(curves)
    face = TB.createFaceFromPlanarWires([wire])
    d = {'x': V(1, 0, 0), 'y': V(0, 1, 0), 'z': V(0, 0, 1)}[axis]
    d.scaleBy((a1 - a0) * CM)
    # sweep the planar face along a straight line by lofting two faces is not
    # available, so build the solid from the face and its translated copy.
    return _extrude_face(face, d)


def _extrude_face(face, vec):
    """TemporaryBRepManager has no extrude: add the face as a sheet body, run a
    direct-mode extrude in the right direction, copy the result, clean up."""
    comp = design().rootComponent
    tmp = comp.bRepBodies.add(face)
    f = tmp.faces.item(0)
    _, n = f.evaluator.getNormalAtPoint(f.pointOnFace)
    direction = (adsk.fusion.ExtentDirections.PositiveExtentDirection
                 if n.dotProduct(vec) >= 0 else
                 adsk.fusion.ExtentDirections.NegativeExtentDirection)
    ext_in = comp.features.extrudeFeatures.createInput(
        f, adsk.fusion.FeatureOperations.NewBodyFeatureOperation)
    ext_in.setOneSideExtent(adsk.fusion.DistanceExtentDefinition.create(
        adsk.core.ValueInput.createByReal(vec.length)), direction)
    ext = comp.features.extrudeFeatures.add(ext_in)
    out = TB.copy(ext.bodies.item(0))
    for b in list(ext.bodies):
        b.deleteMe()
    if tmp.isValid:
        tmp.deleteMe()
    return out


def U(a, *rest):
    a = TB.copy(a)
    for b in rest:
        TB.booleanOperation(a, b, adsk.fusion.BooleanTypes.UnionBooleanType)
    return a


def D(a, *rest):
    a = TB.copy(a)
    for b in rest:
        TB.booleanOperation(a, b, adsk.fusion.BooleanTypes.DifferenceBooleanType)
    return a


def rot(body, axis, deg, about=(0, 0, 0)):
    m = adsk.core.Matrix3D.create()
    m.setToRotation(math.radians(deg), V(*axis), P(*about))
    TB.transform(body, m)
    return body


def mv(body, dx, dy, dz):
    m = adsk.core.Matrix3D.create()
    m.translation = V(dx * CM, dy * CM, dz * CM)
    TB.transform(body, m)
    return body


def component(name, parent=None):
    root = design().rootComponent
    parent = parent or root
    for occ in parent.occurrences:
        if occ.component.name == name:
            for b in list(occ.component.bRepBodies):
                b.deleteMe()
            return occ.component
    occ = parent.occurrences.addNewComponent(adsk.core.Matrix3D.create())
    occ.component.name = name
    return occ.component


COLORS = {}


def add(comp, body, name, color=None):
    b = comp.bRepBodies.add(body)
    b.name = name
    if color:
        b.appearance = _appearance(color)
    return b


def _appearance(rgb):
    key = 'SS_%02x%02x%02x' % rgb
    des = design()
    ap = des.appearances.itemByName(key)
    if ap:
        return ap
    # locale independent: biggest library that only holds appearances
    lib = None
    for l in app.materialLibraries:
        if ('Appearance' in l.name or '外観' in l.name) and l.appearances.count:
            lib = l
    base = None
    for i in range(lib.appearances.count):
        a = lib.appearances.item(i)
        if 'Plastic' in a.name or 'プラスチック' in a.name:
            base = a
            break
    base = base or lib.appearances.item(0)
    ap = des.appearances.addByCopy(base, key)
    for p in ap.appearanceProperties:
        if isinstance(p, adsk.core.ColorProperty) and p.value:
            p.value = adsk.core.Color.create(rgb[0], rgb[1], rgb[2], 255)
            break
    return ap


GREY = (200, 200, 200)
DARK = (60, 60, 60)
RED = (220, 40, 40)
GREEN = (40, 170, 70)
BLUE = (40, 90, 210)
ORANGE = (240, 140, 30)
