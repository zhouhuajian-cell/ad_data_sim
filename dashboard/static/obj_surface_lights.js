import * as THREE from '/static/three/three.module.js';

export function setSurfaceLampMode(group, night) {
  group.traverse(o => {
    if(o.userData.verifiedLampHalo)o.visible=night;
    for (const material of (Array.isArray(o.material) ? o.material : [o.material])) {
      if (material?.userData?.verifiedLamp) material.emissiveIntensity = night ? material.userData.lampStrength : 0;
    }
  });
}

// The profile uses normalized Blender coordinates (+X forward, +Z up).
// The GLB preview uses +Y up; select actual mesh triangles, never a glowing box.
export function installSurfaceLights(group, profile, night) {
  if (!profile?.regions?.length) return;
  group.updateMatrixWorld(true);
  const inverse = group.matrixWorld.clone().invert();
  group.traverse(mesh => {
    if (!mesh.isMesh || !mesh.geometry.attributes.normal) return;
    const geometry = mesh.geometry.index ? mesh.geometry.toNonIndexed() : mesh.geometry.clone();
    const position = geometry.attributes.position, normal = geometry.attributes.normal;
    const local = inverse.clone().multiply(mesh.matrixWorld), normalMatrix = new THREE.Matrix3().getNormalMatrix(local);
    const materials = Array.isArray(mesh.material) ? [...mesh.material] : [mesh.material];
    const originalGroups = geometry.groups.map(g => ({...g})), assignments = [], lampSlots = new Map(), gains=new Float32Array(position.count).fill(1);
    const point = new THREE.Vector3(), n = new THREE.Vector3();
    for (let start = 0; start < position.count; start += 3) {
      point.set(0,0,0);n.set(0,0,0);
      for (let j=0;j<3;j++) {
        point.add(new THREE.Vector3().fromBufferAttribute(position,start+j));
        n.add(new THREE.Vector3().fromBufferAttribute(normal,start+j));
      }
      point.multiplyScalar(1/3).applyMatrix4(local);n.applyMatrix3(normalMatrix).normalize();
      const xyz=[point.x,-point.z,point.y], norm=[n.x,-n.z,n.y];
      const original=originalGroups.find(g=>start>=g.start&&start<g.start+g.count)?.materialIndex||0;
      let slot=original;
      for (const region of profile.regions) {
        if (!xyz.every((v,k)=>Math.abs(v-region.center[k])<=region.half_size[k]) || norm.reduce((a,v,k)=>a+v*region.normal[k],0)<region.normal_dot_min) continue;
        const key=original+':'+region.group;
        if (!lampSlots.has(key)) {
          const material=materials[original].clone();material.emissive=new THREE.Color(...region.color);
          material.userData={...material.userData,verifiedLamp:true,lampGroup:region.group,lampStrength:region.strength};
          material.emissiveIntensity=night?region.strength:0;materials.push(material);lampSlots.set(key,materials.length-1);
          material.onBeforeCompile=shader=>{shader.vertexShader='attribute float lampGain; varying float vLampGain;\n'+shader.vertexShader;shader.vertexShader=shader.vertexShader.replace('#include <begin_vertex>','#include <begin_vertex>\nvLampGain=lampGain;');shader.fragmentShader='varying float vLampGain;\n'+shader.fragmentShader;shader.fragmentShader=shader.fragmentShader.replace('#include <emissivemap_fragment>','#include <emissivemap_fragment>\ntotalEmissiveRadiance*=vLampGain;');};
          material.customProgramCacheKey=()=> 'verified-lamp-gain-v1';
        }
        for(let j=0;j<3;j++){const v=new THREE.Vector3().fromBufferAttribute(position,start+j).applyMatrix4(local),dy=(-v.z-region.center[1])/region.half_size[1],dz=(v.y-region.center[2])/region.half_size[2];gains[start+j]=.30+.70*Math.sqrt(Math.max(0,1-dy*dy-dz*dz));}
        slot=lampSlots.get(key);break;
      }
      assignments.push(slot);
    }
    geometry.clearGroups();
    for (let i=0;i<assignments.length;) {
      let end=i+1;while(end<assignments.length&&assignments[end]===assignments[i])end++;
      geometry.addGroup(i*3,(end-i)*3,assignments[i]);i=end;
    }
    geometry.setAttribute('lampGain',new THREE.BufferAttribute(gains,1));mesh.geometry=geometry;mesh.material=materials;
  });
  const canvas=document.createElement('canvas');canvas.width=canvas.height=64;const context=canvas.getContext('2d'),gradient=context.createRadialGradient(32,32,0,32,32,32);gradient.addColorStop(0,'rgba(255,255,255,.6)');gradient.addColorStop(.3,'rgba(255,255,255,.2)');gradient.addColorStop(1,'rgba(255,255,255,0)');context.fillStyle=gradient;context.fillRect(0,0,64,64);const texture=new THREE.CanvasTexture(canvas);
  for(const region of profile.regions){const material=new THREE.SpriteMaterial({map:texture,color:new THREE.Color(...region.color),transparent:true,opacity:.18,blending:THREE.AdditiveBlending,depthWrite:false,toneMapped:false}),sprite=new THREE.Sprite(material);sprite.userData.verifiedLampHalo=true;sprite.visible=night;sprite.position.set(region.center[0]+region.normal[0]*.012,region.center[2],-region.center[1]);const diameter=Math.max(region.half_size[1],region.half_size[2])*4;sprite.scale.set(diameter,diameter,1);group.add(sprite);}
}
