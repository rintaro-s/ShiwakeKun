# Export printable STLs (one file per unique part), plus .f3d and .step of the
# whole assembly.  Run from Fusion after building the model.
import os
import adsk.core, adsk.fusion
import sorter_lib as L

# identical parts: (component, body) -> (file name, qty); others listed in SKIP
LANE_SHARED = ['LaneBase', 'Lever', 'Rotor', 'Bowl', 'TrayA', 'TrayB']
SAME = {
    'Eccentric_M3': ('Eccentric', 4),
    'YokeRod_M3': ('YokeRod_front(M3,M5)', 2), 'YokeRod_M4': ('YokeRod_back(M4,M6)', 2),
    'YokeGuide_M3': ('YokeGuide_front(M3,M5)', 2), 'YokeGuide_M4': ('YokeGuide_back(M4,M6)', 2),
    'PillowBlock_1': ('PillowBlock', 3),
}
SKIP = ['Eccentric_M4', 'Eccentric_M5', 'Eccentric_M6', 'YokeRod_M5', 'YokeRod_M6',
        'YokeGuide_M5', 'YokeGuide_M6', 'PillowBlock_2', 'PillowBlock_3']
NAME = 'ScrewSorter_MxL_v2'


def export_all(outdir):
    des = L.design()
    em = des.exportManager
    root = des.rootComponent
    stl_dir = os.path.join(outdir, 'stl')
    os.makedirs(stl_dir, exist_ok=True)
    rows = []
    for occ in root.occurrences:
        comp = occ.component
        lane = comp.name.startswith('03_Lane_')
        for b in comp.bRepBodies:
            if '(buy)' in b.name or b.name in SKIP:
                continue
            if lane and b.name in LANE_SHARED and comp.name != '03_Lane_M3':
                continue
            part, qty = b.name, 1
            if lane and b.name in LANE_SHARED:
                qty = 4
            if b.name in SAME:
                part, qty = SAME[b.name]
            group = '03_Lane' if lane else comp.name
            path = os.path.join(stl_dir, '%s__%s.stl' % (group, part))
            opt = em.createSTLExportOptions(b, path)
            opt.meshRefinement = adsk.fusion.MeshRefinementSettings.MeshRefinementMedium
            em.execute(opt)
            bx = b.boundingBox
            ext = sorted(round((getattr(bx.maxPoint, a) - getattr(bx.minPoint, a)) * 10) for a in 'xyz')
            rows.append((group, part, qty, ext, round(b.volume, 1)))
    em.execute(em.createFusionArchiveExportOptions(os.path.join(outdir, NAME + '.f3d')))
    em.execute(em.createSTEPExportOptions(os.path.join(outdir, NAME + '.step')))
    with open(os.path.join(outdir, 'parts_list.csv'), 'w') as f:
        f.write('group,part,qty,size_mm(sorted),volume_cm3\n')
        for r in rows:
            f.write('%s,%s,%d,%s,%s\n' % (r[0], r[1], r[2], 'x'.join(str(e) for e in r[3]), r[4]))
    return rows
