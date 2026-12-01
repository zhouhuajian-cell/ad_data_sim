"""Append one model library while retaining its native shader nodes."""
def import_native(path):
    import bpy
    before = set(bpy.context.scene.objects)
    with bpy.data.libraries.load(path, link=False) as (src, dst):
        dst.collections = src.collections
        dst.objects = src.objects
    collections = [c for c in dst.collections if c]
    children = {c for parent in collections for c in parent.children}
    roots = [c for c in collections if c not in children and len(c.all_objects)]
    if len(roots) > 1:
        raise ValueError('原生文件包含多个独立集合，请在 Blender 中整理为单个模型集合后导入')
    for c in roots: bpy.context.scene.collection.children.link(c)
    contained = {o for c in collections for o in c.all_objects}
    for o in dst.objects:
        if o and o not in contained: bpy.context.scene.collection.objects.link(o)
    bpy.context.view_layer.update()
    # Evaluate modifiers/instances once; native materials remain attached.
    deps = bpy.context.evaluated_depsgraph_get()
    originals = set(bpy.context.scene.objects) - before
    meshes = []
    for inst in deps.object_instances:
        ob = inst.object
        parent = getattr(inst, 'parent', None)
        if ob.original not in originals and (parent is None or parent.original not in originals): continue
        if ob.type != 'MESH' or ob.hide_render: continue
        mesh = bpy.data.meshes.new_from_object(ob, preserve_all_data_layers=True, depsgraph=deps)
        new = bpy.data.objects.new(ob.name + '_native', mesh)
        meshes.append((new, inst.matrix_world.copy()))
    for ob in originals: bpy.data.objects.remove(ob, do_unlink=True)
    for ob, matrix in meshes:
        bpy.context.scene.collection.objects.link(ob)
        ob.matrix_world = matrix
    bpy.context.view_layer.update()
    return [ob for ob, _ in meshes]
