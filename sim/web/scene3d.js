import {createGaussians} from '/assets/gaussians.js';
/* Local Three.js renderer. Gazebo drives pose; Nav2 drives the displayed route. */
const el = id => document.getElementById(id);
async function boot() {
  const THREE = await import('three');
  const {OrbitControls} = await import('/assets/vendor/OrbitControls.js');
  const response = await fetch('/api/sim/scene');
  if (!response.ok) throw new Error('无法加载场景');
  const definition = await response.json();
  const canvas = el('scene'), wrap = el('scene-wrap');
  let renderer;
  try {
    renderer = new THREE.WebGLRenderer({canvas, antialias:false, alpha:false});
  } catch (error) {
    throw new Error('无法初始化 WebGL2，请检查浏览器的硬件加速设置。', {cause: error});
  }
  renderer.setPixelRatio(Math.min(devicePixelRatio, 1.75));
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.NoToneMapping;
  const scene = new THREE.Scene();
  scene.background = new THREE.Color('#141414');
  const camera = new THREE.PerspectiveCamera(42,1,.05,100);
  camera.up.set(0,0,1);
  const controls = new OrbitControls(camera,canvas);
  let dirty = true;
  controls.addEventListener('change', () => {dirty=true;});
  controls.enableDamping = true;controls.dampingFactor=.09;
  controls.minDistance=.35;controls.maxDistance=80;controls.maxPolarAngle=Math.PI*.66;
  const sceneCenter=new THREE.Vector3(...(definition.view_center||[0,0,0]));
  controls.target.copy(sceneCenter);
  // All scene geometry stays in ROS coordinates: z up, x forward, y left.
  scene.add(new THREE.HemisphereLight('#e5f2ff','#b8b2a1',2.5));
  const sun = new THREE.DirectionalLight('#fff4d9',3);
  sun.position.set(-5,-4,12);sun.castShadow=true;
  sun.shadow.mapSize.set(2048,2048);
  Object.assign(sun.shadow.camera,{left:-11,right:11,top:10,bottom:-10,near:1,far:30});
  sun.shadow.normalBias=.025;sun.shadow.bias=-.0001;scene.add(sun);
  const fill=new THREE.DirectionalLight('#d6e6ff',1.3);fill.position.set(6,6,8);scene.add(fill);
  const materials=new Map();
  function material(color) {
    if(!materials.has(color))materials.set(color,new THREE.MeshStandardMaterial({color,roughness:.78,metalness:.02}));
    return materials.get(color);
  }
  function mesh(shape,position,color,parent=scene) {
    const m=new THREE.Mesh(shape,material(color));m.position.set(...position);m.castShadow=true;m.receiveShadow=true;parent.add(m);return m;
  }
  function box(position,size,color,parent) {return mesh(new THREE.BoxGeometry(...size),position,color,parent);}
  function cylinder(position,radius,height,color,parent) {
    const geo=new THREE.CylinderGeometry(radius,radius,height,24);geo.rotateX(Math.PI/2);
    return mesh(geo,position,color,parent);
  }
  const gaussians = definition.gaussians;
  const pointUrl = definition.point_cloud?.preview_url;
  const loading = el('scene-loading');
  let mode = 'rgb', previewCloud, scanCloud, sparkCloud, spark;
  let complete = false, slow = false, loadTimer;
  if (!gaussians?.url && !gaussians?.ply_url) {
    document.querySelector('button[data-view="rgb"]').textContent =
      pointUrl ? '扫描点云预览' : '几何场景';
  }
  async function loadPreview() {
    if (!gaussians?.url) return;
    // Leave GPU capacity for Spark's first frame while both assets are present.
    const cloud = await createGaussians(gaussians, gaussians.ply_url ? 125000 : gaussians.count);
    renderer.getDrawingBufferSize(cloud.material.uniforms.viewport.value);
    previewCloud = cloud;
    scene.add(cloud);
    refreshView();
  }
  async function loadPoints() {
    if (!pointUrl) return;
    const pointResponse=await fetch(pointUrl);
    if(!pointResponse.ok)throw new Error('无法下载 PLY 场景点云预览');
    const pointData=new Float32Array(await pointResponse.arrayBuffer());
    if(pointData.length%8!==0)throw new Error('PLY 场景点云预览格式错误');
    const pointBuffer=new THREE.InterleavedBuffer(pointData,8);
    const pointGeometry=new THREE.BufferGeometry();
    pointGeometry.setAttribute('position',new THREE.InterleavedBufferAttribute(pointBuffer,3,0));
    pointGeometry.setAttribute('color',new THREE.InterleavedBufferAttribute(pointBuffer,3,3));
    pointGeometry.setAttribute('aSize',new THREE.InterleavedBufferAttribute(pointBuffer,1,6));
    pointGeometry.setAttribute('aOpacity',new THREE.InterleavedBufferAttribute(pointBuffer,1,7));
    pointGeometry.computeBoundingSphere();
    const pointMaterial=new THREE.ShaderMaterial({
      transparent:true,depthWrite:false,depthTest:true,toneMapped:false,
      uniforms:{uViewportHeight:{value:wrap.clientHeight*renderer.getPixelRatio()},uTanHalfFov:{value:Math.tan(camera.fov*Math.PI/360)}},
      vertexShader:`attribute vec3 color;attribute float aSize;attribute float aOpacity;varying vec3 vColor;varying float vOpacity;uniform float uViewportHeight;uniform float uTanHalfFov;void main(){vColor=color;vOpacity=aOpacity;vec4 mvPosition=modelViewMatrix*vec4(position,1.0);gl_Position=projectionMatrix*mvPosition;float px=aSize*uViewportHeight/(2.0*uTanHalfFov*max(0.1,-mvPosition.z));gl_PointSize=clamp(px,1.0,40.0);}`,
      fragmentShader:`varying vec3 vColor;varying float vOpacity;void main(){vec2 p=gl_PointCoord-vec2(0.5);float r2=dot(p,p)*4.0;if(r2>1.0)discard;float alpha=exp(-4.5*r2)*vOpacity;if(alpha<0.025)discard;gl_FragColor=vec4(vColor,alpha);}`,
    });
    scanCloud=new THREE.Points(pointGeometry,pointMaterial);scanCloud.name='flyfield-ply-gaussian-center-preview';scanCloud.frustumCulled=false;scene.add(scanCloud);
    refreshView();
  }
  if (!pointUrl) {
    box([0,0,-.28],[14.3,10.3,.32],'#b2c1ba');
    const ground=box([0,0,-.49],[120,120,.1],'#e7eeea');ground.castShadow=false;
    for(const o of definition.objects) {
      if(o.shape==='box')box(o.position,o.size,o.color);
      if(o.shape==='cylinder')cylinder(o.position,o.radius,o.height,o.color);
      if(o.shape==='sphere')mesh(new THREE.SphereGeometry(o.radius,16,12),o.position,o.color);
    }
  }
  function texture(text,fg,bg,width=384,height=96) {
    const c=document.createElement('canvas');c.width=width;c.height=height;
    const ctx=c.getContext('2d');
    if(bg){ctx.fillStyle=bg;ctx.beginPath();ctx.roundRect(3,3,width-6,height-6,26);ctx.fill();}
    ctx.fillStyle=fg;ctx.font='600 52px "Noto Sans CJK SC", sans-serif';ctx.textAlign='center';ctx.textBaseline='middle';ctx.fillText(text,width/2,height/2);
    const t=new THREE.CanvasTexture(c);t.colorSpace=THREE.SRGBColorSpace;return t;
  }
  for(const room of definition.rooms) {
    const plane=new THREE.Mesh(new THREE.PlaneGeometry(2.3,.46),new THREE.MeshBasicMaterial({map:texture(room.en,'#657d75',null),transparent:true,depthWrite:false}));
    plane.position.set(...room.position,.015);scene.add(plane);
  }
  const liveTargetMarker=new THREE.Group();liveTargetMarker.visible=false;scene.add(liveTargetMarker);
  const liveTargetHalo=new THREE.Mesh(new THREE.RingGeometry(.23,.30,48),
    new THREE.MeshBasicMaterial({color:'#efae34',side:THREE.DoubleSide,transparent:true,opacity:.95,toneMapped:false}));
  liveTargetHalo.position.z=.12;liveTargetMarker.add(liveTargetHalo);
  const liveTargetLabel=new THREE.Sprite(new THREE.SpriteMaterial({map:texture('⌖  检索目标','#fff','#8a671fed'),depthTest:false,depthWrite:false,toneMapped:false}));
  liveTargetLabel.position.z=.66;liveTargetLabel.scale.set(2.3,.58,1);liveTargetMarker.add(liveTargetLabel);
  let liveTargetId='';
  // TurtleBot3 Waffle visual proxy: geometry scale matches the simulated platform.
  const robot=new THREE.Group();scene.add(robot);robot.visible=false;
  box([-.02,0,.12],[.3,.3,.09],'#283e47',robot);
  box([-.02,0,.19],[.31,.31,.035],'#d6d7cb',robot);
  box([-.02,0,.07],[.31,.31,.022],'#d6d7cb',robot);
  for(const y of [-.16,.16]) {
    const wheel=new THREE.Mesh(new THREE.CylinderGeometry(.067,.067,.035,24),material('#26383e'));
    wheel.position.set(0,y,.067);robot.add(wheel);
    const hub=new THREE.Mesh(new THREE.CylinderGeometry(.031,.031,.04,16),material('#8e9b9e'));hub.position.copy(wheel.position);robot.add(hub);
  }
  for(const x of [-.12,.09])for(const y of [-.12,.12])cylinder([x,y,.15],.012,.18,'#9a9f94',robot);
  cylinder([-.064,0,.235],.055,.07,'#263e44',robot);
  cylinder([-.064,0,.273],.045,.008,'#12b99b',robot);
  box([.15,0,.17],[.02,.16,.035],'#0f302f',robot);
  const robotLabel=new THREE.Sprite(new THREE.SpriteMaterial({map:texture('ROBOT 11','#ffffff','#206453'),depthTest:false,depthWrite:false,toneMapped:false}));
  robotLabel.position.set(0,0,.9);robotLabel.scale.set(1.5,.375,1);robot.add(robotLabel);
  const halo=new THREE.Mesh(new THREE.RingGeometry(.25,.28,48),new THREE.MeshBasicMaterial({color:'#0fa68f',transparent:true,opacity:.65,side:THREE.DoubleSide}));halo.position.z=.012;robot.add(halo);
  const route=new THREE.Line(new THREE.BufferGeometry(),new THREE.LineBasicMaterial({color:'#e1a535',linewidth:2}));scene.add(route);
  const scan=new THREE.Points(new THREE.BufferGeometry(),new THREE.PointsMaterial({color:'#19a995',size:.035,transparent:true,opacity:.7}));scan.position.set(0,0,.19);robot.add(scan);scan.visible=false;
  let lastState={},lastReceived=0,lastFrame=performance.now(),pathKey='',scanKey=0,hasPose=false;
  const trajectory = new THREE.Line(new THREE.BufferGeometry(), new THREE.LineBasicMaterial({color:'#45daa8', depthTest:false}));
  scene.add(trajectory);
  const visited = [];
  let episode;
  const targetPose=new THREE.Vector3();let targetYaw=0;
  function geometry(object,points) {object.geometry.dispose();object.geometry=new THREE.BufferGeometry().setFromPoints(points);}
  function update(state) {
    lastState=state;lastReceived=performance.now();
    const fresh=state.connected&&state.scene_id===definition.id&&Date.now()/1000-state.world_pose_updated_at<3;
    if (robot.visible !== !!fresh) dirty = true;
    robot.visible=!!fresh;route.visible=!!fresh;
    if(fresh&&state.world_pose) {
      const p=state.world_pose;targetPose.set(p.x,p.y,Math.max(0,p.z||0));targetYaw=p.yaw;
      if(!hasPose){robot.position.copy(targetPose);robot.rotation.z=targetYaw;hasPose=true;}
      if (episode !== state.camera?.episode_id) { episode = state.camera?.episode_id; visited.length = 0; }
      if (!visited.length || visited.at(-1).distanceTo(targetPose) > .035) {
        visited.push(new THREE.Vector3(p.x,p.y,.06));
        if (visited.length > 3000) visited.shift();
        geometry(trajectory,visited);
      }
      canvas.dataset.pose=JSON.stringify(p);canvas.dataset.poseSource='gazebo';
    }
    el('telemetry-speed').textContent=fresh?`${(state.speed||0).toFixed(2)} m/s`:'— m/s';
    el('scene-connection').textContent=fresh?'● 实时物理仿真':'○ 等待仿真数据';
    el('scene-connection').classList.toggle('offline',!fresh);
    const next=JSON.stringify(state.path||[]);
    if(next!==pathKey){dirty=true;pathKey=next;geometry(route,(state.path||[]).map(p=>new THREE.Vector3(p[0],p[1],.04)));}
    if(scanKey!==state.scan_updated_at){dirty ||= el('show-scan').checked;scanKey=state.scan_updated_at;geometry(scan,(state.scan||[]).map(p=>new THREE.Vector3(p[0],p[1],0)));}
    const scanVisible=el('show-scan').checked&&Date.now()/1000-state.scan_updated_at<3;
    if (scan.visible !== scanVisible) dirty = true;
    scan.visible=scanVisible;
    const semantic=state.semantic_target;
    const center=semantic?.object_center_map||semantic?.center_map;
    if (!!semantic?.object_id !== liveTargetMarker.visible) dirty = true;
    if(semantic?.object_id&&Array.isArray(center)&&center.length>=3){
      liveTargetMarker.visible=true;liveTargetMarker.position.set(center[0],center[1],center[2]);
      if(liveTargetId!==semantic.object_id){
        dirty=true;liveTargetId=semantic.object_id;
        const oldMap=liveTargetLabel.material.map;
        liveTargetLabel.material.map=texture('⌖  '+(semantic.object_name||semantic.name||'检索目标'),'#fff','#8a671fed');
        liveTargetLabel.material.needsUpdate=true;oldMap?.dispose();
      }
    }else{liveTargetMarker.visible=false;liveTargetId='';}
  }
  function refreshView() {
    const rgb = mode === 'rgb';
    const rendererType = complete ? 'spark' : previewCloud ? 'preview' : scanCloud ? 'legacy-points' : !pointUrl ? 'geometry' : '';
    canvas.dataset.sceneRenderer = rendererType;
    if (previewCloud) previewCloud.visible = rgb && !complete;
    if (sparkCloud) sparkCloud.visible = rgb;
    if (spark) spark.visible = rgb;
    if (scanCloud) scanCloud.visible = mode === 'points' || (rgb && !complete && !previewCloud);
    refreshLoading();
    dirty = true;
  }
  function refreshLoading() {
    const kind = canvas.dataset.sceneRenderer;
    const preview = kind === 'preview' ? '3DGS 预览' : kind === 'legacy-points' ? '点云预览' : '';
    const message = loading.dataset.message;
    loading.textContent = message && preview ? `当前显示${preview} · ${message}` : message || '';
    loading.classList.toggle('compact', !!kind);
    loading.hidden = mode !== 'rgb' || !message;
  }
  function setLoadStatus(phase, message) {
    canvas.dataset.sceneLoad = phase;
    loading.dataset.message = message;
    refreshLoading();
  }
  function usePreview(error) {
    clearTimeout(loadTimer);
    if (sparkCloud) { scene.remove(sparkCloud); sparkCloud.dispose(); sparkCloud = undefined; }
    if (spark) { scene.remove(spark); spark.dispose(); spark = undefined; }
    complete = false;
    delete canvas.dataset.activeGaussians;
    delete canvas.dataset.sourceGaussians;
    setLoadStatus('failed', '完整 3DGS 加载失败');
    refreshView();
    console.warn('完整 3DGS 加载失败', error);
  }
  async function loadFullScene() {
    setLoadStatus('download', '正在下载完整 3DGS…');
    loadTimer = setTimeout(() => {
      slow = true;
      setLoadStatus('slow', '完整 3DGS 加载较慢');
    }, 20000);
    const {SparkRenderer, SplatMesh} = await import('/assets/vendor/spark.module.min.js');
    const mesh = new SplatMesh({
      url: gaussians.ply_url,
      lod: true,
      raycastable: false,
      onProgress: event => {
        if (slow || !event.lengthComputable || event.total <= 0) return;
        if (event.loaded >= event.total) {
          setLoadStatus('decode', '下载完成，正在解析 3DGS 并构建细节层级…');
        } else {
          setLoadStatus('download', `正在下载完整 3DGS · ${Math.floor(100*event.loaded/event.total)}%`);
        }
      },
    });
    try {
      await mesh.initialized;
    } catch (error) {
      mesh.dispose();
      throw error;
    }
    sparkCloud = mesh;
    // Spark still selects from the entire PLY, within the workbench viewport's LOD budget.
    spark = new SparkRenderer({renderer, lodSplatCount: 500000, onDirty: () => {dirty=true;}});
    scene.add(spark, sparkCloud);
    if (!slow) setLoadStatus('draw', '正在绘制完整 3DGS 首帧…');
    refreshView();
  }
  function view(nextMode) {
    mode = nextMode;
    canvas.hidden = mode === 'robot' || mode === 'map';
    refreshView();
    window.dispatchEvent(new CustomEvent('holo-view',{detail:mode}));
    controls.update();
    for(const button of document.querySelectorAll('button[data-view]'))button.classList.toggle('active',button.dataset.view===mode);
    canvas.dataset.view=mode;
  }
  for(const b of document.querySelectorAll('button[data-view]'))b.onclick=()=>view(b.dataset.view);
  el('show-scan').onchange=()=>update(lastState);
  el('scene-fullscreen').onclick=async()=>{try{if(document.fullscreenElement)await document.exitFullscreen();else await wrap.requestFullscreen();}catch{el('scene-error').textContent='当前浏览器不支持全屏，可使用浏览器缩放。';el('scene-error').hidden=false;}};
  new ResizeObserver(() => {
    const w=wrap.clientWidth,h=wrap.clientHeight; dirty = true;
    renderer.setSize(w,h,false);camera.aspect=w/h;camera.updateProjectionMatrix();
    if (previewCloud) renderer.getDrawingBufferSize(previewCloud.material.uniforms.viewport.value);
    if(scanCloud)scanCloud.material.uniforms.uViewportHeight.value=h*renderer.getPixelRatio();
  }).observe(wrap);
  canvas.addEventListener('webglcontextlost',e=>{e.preventDefault();el('scene-error').textContent='3D 显示连接中断，请刷新页面恢复。';el('scene-error').hidden=false;});
  function resetView() {
    camera.position.set(sceneCenter.x-3, sceneCenter.y-1.6, 1.65);
    controls.target.set(sceneCenter.x+3, sceneCenter.y+.2, .95);
    controls.update();
  }
  el('scene-reset').onclick = resetView;
  resetView();
  window.holoView={update};view('rgb');
  let lastRendered = 0;
  function frame(now) {
    const dt=Math.min((now-lastFrame)/1000,.1);lastFrame=now;
    if(now-lastReceived>3000&&robot.visible){robot.visible=false;route.visible=false;dirty=true;el('scene-connection').textContent='○ 仿真数据已中断';}
    if(robot.visible){
      const angle=Math.atan2(Math.sin(targetYaw-robot.rotation.z),Math.cos(targetYaw-robot.rotation.z));
      if (robot.position.distanceToSquared(targetPose)>.000025 || Math.abs(angle)>.01) dirty = true;
      robot.position.lerp(targetPose,1-Math.exp(-dt*14));
      robot.rotation.z+=angle*(1-Math.exp(-dt*14));
    }
    if (!canvas.hidden) controls.update();
    if (!canvas.hidden && dirty) {
      const start = performance.now();
      if (now-lastRendered < 32) { requestAnimationFrame(frame); return; }
      lastRendered = now;
      dirty = false;
      if (previewCloud?.visible) previewCloud.sortGaussians(camera);
      try {
        renderer.render(scene,camera);
      } catch (error) {
        if (!spark) throw error;
        usePreview(error);
      }
      if (spark?.visible) {
        canvas.dataset.activeGaussians = spark.activeSplats;
        // Spark initially sorts a single root splat, before it has refined the view.
        if (!complete && spark.activeSplats >= Math.min(2, gaussians.source_count || 2)) {
          complete = true;
          clearTimeout(loadTimer);
          canvas.dataset.sourceGaussians = gaussians.source_count;
          setLoadStatus('ready', '');
          refreshView();
        }
      }
      if ((mode === 'rgb' && canvas.dataset.sceneRenderer) || (mode === 'points' && scanCloud)) {
        canvas.dataset.rendered='true';
      }
      canvas.dataset.frameMs = (performance.now()-start).toFixed(1);
    }
    requestAnimationFrame(frame);
  }
  setLoadStatus('preview', '正在加载扫描场景…');
  requestAnimationFrame(frame);
  Promise.allSettled([loadPreview(), loadPoints()]).then(results => {
    const failures = results.filter(result => result.status === 'rejected');
    for (const failure of failures) console.warn('扫描场景预览加载失败', failure.reason);
    if (!gaussians?.ply_url) {
      const failed = failures.length > 0 && !previewCloud && !scanCloud;
      setLoadStatus(failed ? 'failed' : 'ready', failed ? '扫描场景预览加载失败' : '');
    }
  });
  if (gaussians?.ply_url) loadFullScene().catch(usePreview);
  // HTTP polling in app.js remains the fallback if a proxy blocks WebSockets.
  function connect(){
    const socket=new WebSocket(`${location.protocol==='https:'?'wss':'ws'}://${location.host}/api/sim/live`);
    socket.onmessage=event=>{const state=JSON.parse(event.data);update(state);window.dispatchEvent(new CustomEvent('holo-state',{detail:state}));};
    socket.onclose=()=>setTimeout(connect,2000);
    socket.onerror=()=>socket.close();
  }
  connect();
}
boot().catch(error=>{
  document.getElementById('scene-loading').hidden=true;
  const message=document.getElementById('scene-error');message.textContent='3D 视图加载失败：'+error.message;message.hidden=false;
});
