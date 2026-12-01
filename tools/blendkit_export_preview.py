import sys
import bpy
import os
sys.path.insert(0, os.path.dirname(__file__))
from blendkit_native import import_native

source, target = sys.argv[sys.argv.index('--') + 1:]
bpy.ops.wm.read_factory_settings(use_empty=True)
objects = import_native(source)
if not objects: raise ValueError('模型中没有可预览的网格')
bpy.ops.object.select_all(action='DESELECT')
for ob in objects: ob.select_set(True)
bpy.context.view_layer.objects.active = objects[0]
for image in bpy.data.images:
    w,h=image.size
    if max(w,h)>2048:
        ratio=2048./max(w,h);image.scale(max(1,round(w*ratio)),max(1,round(h*ratio)))
bpy.ops.export_scene.gltf(filepath=target, export_format='GLB', use_selection=True, export_apply=True)
