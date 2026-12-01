"""Experimental split render channels; called explicitly by the offline POC."""
import glob
import os


def export_split_channels(scene, output):
    import bpy
    import numpy as np
    scene.view_layers[0].cycles.use_pass_shadow_catcher = True
    scene.use_nodes = True
    tree=scene.node_tree;tree.nodes.clear()
    layers=tree.nodes.new('CompositorNodeRLayers');layers.scene=scene
    composite=tree.nodes.new('CompositorNodeComposite')
    tree.links.new(layers.outputs['Image'],composite.inputs['Image'])
    directory=os.path.splitext(output)[0]+'_channels';os.makedirs(directory,exist_ok=True)
    node=tree.nodes.new('CompositorNodeOutputFile');node.base_path=directory
    node.format.file_format='OPEN_EXR';node.format.color_depth='16';node.format.color_mode='RGBA';node.format.exr_codec='ZIP'
    node.file_slots.clear()
    for name,port in [('foreground_linear_','Image'),('shadow_ratio_','Shadow Catcher')]:
        node.file_slots.new(name);tree.links.new(layers.outputs[port],node.inputs[-1])
    scene.render.image_settings.file_format='PNG';scene.render.image_settings.color_mode='RGBA';scene.render.image_settings.color_depth='16';scene.render.filepath=output
    bpy.ops.render.render(write_still=True)
    paths=glob.glob(directory+'/shadow_ratio_*.exr')
    if len(paths)!=1:raise RuntimeError('missing unique shadow ratio pass')
    image=bpy.data.images.load(paths[0]);width,height=image.size
    pixels=np.empty(width*height*4,np.float32);image.pixels.foreach_get(pixels)
    pixels=np.flipud(pixels.reshape(height,width,4))[:,:,:3].copy()
    if not np.isfinite(pixels).all() or pixels.min()<-.01:raise ValueError('invalid shadow pass')
    # Blender RGB -> OpenCV BGR. Preserve physical gains above 1.
    np.savez_compressed(os.path.splitext(output)[0]+'_shadow.npz',ratio=pixels[:,:,::-1].astype(np.float16))
    bpy.data.images.remove(image)
