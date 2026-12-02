"""Read-only identity of the actual initial camera, lighting, geometry and materials."""
import hashlib
import json
import numpy as np
import sapien


def plain(value):
    if isinstance(value,dict):return {str(k):plain(v) for k,v in sorted(value.items())}
    if isinstance(value,(tuple,list)):return [plain(v) for v in value]
    if hasattr(value,'detach'):return value.detach().cpu().tolist()
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,np.generic):return value.item()
    return value


def array_identity(value):
    a=np.ascontiguousarray(value)
    return {'shape':list(a.shape),'dtype':str(a.dtype),'sha256':hashlib.sha256(a.tobytes()).hexdigest()}


def pose(value):return plain(np.r_[value.p,value.q])


def texture(value):
    if value is None:return None
    return {**array_identity(value.download()),**{k:plain(getattr(value,k)) for k in
        ('width','height','channels','format','mipmap_levels','filter_mode','address_mode','is_srgb')}}


def material(value):
    scalars=('base_color','emission','specular','roughness','metallic','transmission','ior','transmission_roughness')
    textures=('base_color','emission','roughness','metallic','normal','transmission')
    return {**{k:plain(getattr(value,k)) for k in scalars},
            'textures':{k:texture(getattr(value,k+'_texture')) for k in textures}}


def snapshot(task,obs):
    cameras={}
    for name,sensor in sorted(task._sensors.items()):
        cfg=sensor.config
        cameras[name]={k:plain(getattr(cfg,k)) for k in ('uid','width','height','fov','near','far','intrinsic','shader_pack')}
        cameras[name].update(local_pose=plain(cfg.pose.raw_pose),
            shader_config=plain({'shader_pack':cfg.shader_config.shader_pack,
                'texture_names':cfg.shader_config.texture_names,'shader_pack_config':cfg.shader_config.shader_pack_config}))
    scenes=[]
    for scene in task.scene.sub_scenes:
        system=scene.render_system
        # Native SWEEP does not install an environment map. Fail closed if this changes.
        assert system.cubemap is None,'Unrecorded cubemap requires a content identity'
        lights=[]
        for light in system.get_lights():
            row={'type':type(light).__name__,'global_pose':pose(light.global_pose)}
            for k in ('color','shadow','shadow_near','shadow_far','shadow_map_size','shadow_half_size','inner_fov','outer_fov'):
                if hasattr(light,k):row[k]=plain(getattr(light,k))
            lights.append(row)
        bodies=[]
        for entity in scene.entities:
            for component in entity.components:
                if not isinstance(component,sapien.render.RenderBodyComponent):continue
                shapes=[]
                for shape in component.render_shapes:
                    row={'type':type(shape).__name__,'local_pose':pose(shape.local_pose),'front_face':shape.front_face}
                    for k in ('scale','half_size','half_length','radius'):
                        if hasattr(shape,k):row[k]=plain(getattr(shape,k))
                    row['parts']=[{'material':material(part.material),**{k:array_identity(getattr(part,"get_"+k)())
                        for k in ('vertices','triangles','vertex_normal','vertex_uv')}} for part in shape.parts]
                    shapes.append(row)
                bodies.append({'entity_name':entity.name,'pose':pose(entity.pose),'visibility':component.visibility,
                    'shading_mode':component.shading_mode,'shapes':shapes})
        scenes.append({'ambient_light':plain(system.ambient_light),'cubemap':None,
            'lights':sorted(lights,key=lambda x:json.dumps(x,sort_keys=True)),
            'bodies':sorted(bodies,key=lambda x:json.dumps(x,sort_keys=True))})
    return {'sensor_param':plain(obs['sensor_param']),'cameras':cameras,'scenes':scenes,
            'global_renderer':{'shader_pack':task.shader_pack,'msaa':sapien.render.get_msaa(),
                'camera_shader_dir':sapien.render.get_camera_shader_dir()}}
