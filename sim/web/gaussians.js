import * as THREE from 'three';

// Draw from back to front. Covariances stay in map coordinates and are
// projected with the camera Jacobian, as in the optical RGB-D rasterizer.
export async function createGaussians(definition, maxSplats = definition.count) {
  const response = await fetch(definition.url);
  if (!response.ok) throw new Error('无法加载扫描高斯资产');
  const source = new Float32Array(await response.arrayBuffer());
  const stride = definition.stride_f32, sourceCount = definition.count;
  if (stride !== 13 || source.length !== sourceCount*stride || !sourceCount) throw new Error('扫描高斯资产损坏');
  const count = Math.min(sourceCount, maxSplats);
  const packed = count === sourceCount ? source : new Float32Array(count*stride);
  const textureWidth = 2048;
  const rgba = new Float32Array(textureWidth*Math.ceil(count*4/textureWidth)*4);
  for (let i = 0; i < count; i++) {
    const offset = Math.floor(i*sourceCount/count)*stride;
    const fields = source.subarray(offset, offset+stride);
    if (packed !== source) packed.set(fields, i*stride);
    rgba.set(fields, 16*i);
  }
  const data = new THREE.DataTexture(rgba, textureWidth, rgba.length/(textureWidth*4), THREE.RGBAFormat, THREE.FloatType);
  data.needsUpdate = true;
  const geometry = new THREE.InstancedBufferGeometry();
  geometry.setAttribute('position', new THREE.Float32BufferAttribute([-1,-1,0, 1,-1,0, -1,1,0, 1,1,0], 3));
  geometry.setIndex([0,1,2, 2,1,3]);
  const order = new THREE.InstancedBufferAttribute(new Float32Array(count), 1);
  order.setUsage(THREE.DynamicDrawUsage);
  geometry.setAttribute('splatId', order);
  geometry.instanceCount = 0;
  const material = new THREE.ShaderMaterial({
    glslVersion: THREE.GLSL3,
    uniforms: {data: {value: data}, viewport: {value: new THREE.Vector2()}},
    transparent: true, depthWrite: false, depthTest: false, toneMapped: false,
    vertexShader: `
      in float splatId;
      uniform highp sampler2D data;
      uniform vec2 viewport;
      out vec3 rgb;
      out float opacity;
      out vec2 gaussianUv;
      vec4 readField(int index) {
        return texelFetch(data, ivec2(index%2048,index/2048),0);
      }
      void main() {
        int index = int(splatId)*4;
        vec4 first = readField(index), second = readField(index+1);
        vec4 third = readField(index+2), fourth = readField(index+3);
        rgb = vec3(first.w, second.xy);
        opacity = second.z;
        vec4 center = modelViewMatrix*vec4(first.xyz,1.);
        if (-center.z < .05 || opacity < .004) {
          gl_Position = vec4(2.,2.,2.,1.);
          return;
        }
        mat3 cov = mat3(second.w,third.x,third.y, third.x,third.z,third.w, third.y,third.w,fourth.x);
        vec2 focal = vec2(projectionMatrix[0][0],projectionMatrix[1][1])*viewport*.5;
        mat3 inverseRotation = transpose(mat3(modelViewMatrix));
        float invZ = -1./center.z;
        if (any(greaterThan(abs(center.xy*invZ)*focal,.75*viewport))) {
          gl_Position = vec4(2.,2.,2.,1.);
          return;
        }
        vec3 jx = inverseRotation*(focal.x*invZ*vec3(1.,0.,center.x*invZ));
        vec3 jy = inverseRotation*(focal.y*invZ*vec3(0.,1.,center.y*invZ));
        float xx = dot(jx,cov*jx)+.3, yy = dot(jy,cov*jy)+.3, xy = dot(jx,cov*jy);
        float mean = .5*(xx+yy), delta = length(vec2(.5*(xx-yy),xy));
        float angle = .5*atan(xy,.5*(xx-yy)+1e-8);
        vec2 axis = vec2(cos(angle),sin(angle));
        vec2 offset = axis*(position.x*sqrt(max(.3,mean+delta)))
                    + vec2(-axis.y,axis.x)*(position.y*sqrt(max(.3,mean-delta)));
        gaussianUv = 3.*position.xy;
        gl_Position = projectionMatrix*center;
        gl_Position.xy += gl_Position.w*6.*offset/viewport;
      }
    `,
    fragmentShader: `
      in vec3 rgb;
      in float opacity;
      in vec2 gaussianUv;
      out vec4 color;
      void main() {
        float radius = dot(gaussianUv,gaussianUv);
        float alpha = min(.995, opacity*exp(-.5*radius));
        if (radius>9. || alpha<1./255.) discard;
        color = vec4(rgb,alpha);
      }
    `,
  });
  const cloud = new THREE.Mesh(geometry, material);
  cloud.frustumCulled = false;
  cloud.renderOrder = -100;
  const keys = new Uint16Array(count), bins = new Uint32Array(65536);
  let previous;
  cloud.sortGaussians = camera => {
    camera.updateMatrixWorld();
    const m = camera.matrixWorldInverse.elements;
    const state = [m[2],m[6],m[10],m[14]];
    if (previous?.every((value,i) => Math.abs(value-state[i]) < 1e-4)) return;
    previous = state;
    bins.fill(0);
    // Quantized 2 mm ordering over the spectator camera's 100 m depth range.
    for (let i = 0; i < count; i++) {
      const p = i*stride;
      const z = -(state[0]*packed[p]+state[1]*packed[p+1]+state[2]*packed[p+2]+state[3]);
      keys[i] = z>.05 && z<100 ? 65535-Math.round(z*640) : 0;
      if (keys[i]) bins[keys[i]]++;
    }
    let visible = 0;
    for (let bin = 1; bin < bins.length; bin++) {
      const size = bins[bin];
      bins[bin] = visible;
      visible += size;
    }
    for (let i = 0; i < count; i++) {
      if (keys[i]) order.array[bins[keys[i]]++] = i;
    }
    order.needsUpdate = true;
    geometry.instanceCount = visible;
  };
  return cloud;
}
