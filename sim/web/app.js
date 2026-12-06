'use strict';
const $ = id => document.getElementById(id);
const labels = {planning:'正在规划',initialized:'正在初始化',validated:'计划已验证',running:'正在执行',waiting_for_clarification:'等待补充说明',replanning:'正在重新规划',completed:'已完成',failed:'执行失败',planning_failed:'规划失败',validation_failed:'验证失败',execution_failed:'执行失败',cancelled:'已中止',interrupted:'已中断',stop_failed:'停止请求失败',pending:'等待执行',passed:'已完成'};
const eventLabels = {instruction_received:'收到指令',dag_generated:'任务计划已生成',dag_generation_failed:'规划失败',virtual_validation_completed:'计划验证',node_execution_started:'开始执行',node_execution_finished:'步骤结束',navigation_trigger_requested:'请求导航',navigation_trigger_accepted:'导航请求已接收',navigation_trigger_failed:'导航请求失败',navigation_wait_started:'等待到点反馈',navigation_wait_completed:'已到达目标',navigation_wait_timeout:'等待到点超时',arm_trigger_requested:'请求模拟臂部动作',arm_trigger_accepted:'模拟动作已接收',arm_wait_completed:'模拟动作等待结束',physical_execution_completed:'任务执行结束',user_clarification_requested:'Agent 请求补充说明',user_clarification_received:'已收到补充说明',agent_replanning_started:'开始恢复规划',agent_replanning_finished:'恢复规划结束',scene_graph_query_completed:'场景图检索完成'};
eventLabels.visual_grounding_completed='虚拟 RGB-D 目标检索';
eventLabels.visual_grounding_failed='视觉检索不可用';
eventLabels.active_view_search_started='开始主动环视';
eventLabels.active_view_search_finished='环视完成';
eventLabels.active_view_search_target_found='环视中检出目标';
eventLabels.active_view_search_failed='主动环视失败';
const armLabels = {wave_above_head:'高挥手',wave_under_head:'挥手',high_five:'击掌',turn_back_wave:'转身挥手',hug:'拥抱',release_arm:'放下手臂'};
eventLabels.navigation_failed = '导航失败';
eventLabels.scene_graph_query_completed = '场景图检索完成';
eventLabels.semantic_navigation_trigger_requested = '前往检索目标';
eventLabels.semantic_navigation_trigger_failed = '目标导航失败';
eventLabels.semantic_goal_resolved = '目标转换为可达坐标';
eventLabels.model_api_fallback = '已切换到 Chat Completions 接口';
eventLabels.semantic_arrival_verified = '新视角已复核同一目标';
eventLabels.semantic_target_confirmed_before_navigation = '出发前多帧定位一致';
eventLabels.semantic_arrival_position_confirmed = '已按多帧定位和到点反馈确认';
eventLabels.semantic_arrival_verification_failed = '到达后目标复核失败';
eventLabels.scene_memory_object_verified = '场景记忆已复核目标';
eventLabels.scene_memory_object_not_found = '场景记忆记录上次位置未找到';
eventLabels.scene_memory_verification_update_failed = '场景记忆复核状态未写入';
eventLabels.scene_memory_user_correction_recorded = '用户区域线索已写入空间记忆（非视觉确认）';
eventLabels.scene_memory_user_correction_failed = '用户区域线索写入失败';
eventLabels.clip_fast_retrieval_completed = 'CLIP 快速检索候选';
eventLabels.clip_fast_retrieval_unavailable = 'CLIP 快速检索不可用';
eventLabels.active_exploration_started = '开始 PLY 信息增益探索';
eventLabels.active_exploration_waypoint_started = '前往新观察位姿';
eventLabels.active_exploration_waypoint_failed = '观察位姿未能到达';
eventLabels.active_exploration_view_recorded = '新观察视角已写入空间记忆';
eventLabels.active_exploration_coverage_exhausted = '当前预览覆盖已无新观察位姿';
eventLabels.active_exploration_failed = '信息增益探索请求失败';
eventLabels.active_exploration_goal_cancelled = '超时探索目标已取消';
eventLabels.active_exploration_grounding_retry = '新视角检索失败，正在重试';
eventLabels.active_exploration_target_found = '在新视角检出目标';
eventLabels.active_exploration_finished = '信息增益探索结束';
eventLabels.historical_visual_review = '复核历史候选';
eventLabels.approach_staging_reached = '到达中间观察点';
let tasks = [], selectedId = null, config = null, sceneDefinition = null, state = {}, submitting = false, stopping = false, clarificationReplying = false;
let taskRenderKey = '', cameraTimestamp = 0, viewMode = 'rgb', occupancy, mapRefresh = 0;
async function api(path, options = {}) {
  const response = await fetch(path, {...options, headers:{'Content-Type':'application/json',...options.headers}, signal:AbortSignal.timeout(12000)});
  const data = await response.json();
  if (!response.ok) throw new Error(typeof data.detail === 'string' ? data.detail : '请求失败，请检查输入或服务连接。');
  return data;
}
function notice(message) {$('notice').textContent=message;$('notice').hidden=!message;}
function node(tag, text, cls) {const el=document.createElement(tag); if(text!==undefined)el.textContent=text;if(cls)el.className=cls;return el;}
function badge(id,text,type='') {$(id).textContent=text;$(id).className='badge '+type;}
function activeTask() {return tasks.some(t=>t.state==='active');}
function renderControls() {
  $('send').disabled=submitting||stopping||activeTask()||!config?.configured||!state.connected||!state.nav_ready||!state.camera?.connected;
  const sendText=submitting?'正在提交…':activeTask()?'任务执行中':'发送指令 ↑';
  if($('send').textContent!==sendText)$('send').textContent=sendText;
  $('stop').disabled=stopping||(!activeTask()&&!state.target);
  $('stop').textContent=stopping?'正在停止…':'■ 停止任务';
  $('composer-hint').textContent= !config?.configured?'请先连接模型，配置完成后即可发送指令':activeTask()?'当前任务执行中，可停止后发送新指令':sceneDefinition?'从机器人视角定位目标，结合到点反馈确认结果':'正在读取扫描场景…';
}
function targetLabel(n) {if(n.retrieved_object)return '前往'+n.retrieved_object.name;return n.skill==='navigation'?(n.target.startsWith('scene_object__')?'前往场景图目标':'前往'+n.target):(armLabels[n.target]||n.target)+'（模拟）';}
function renderTasks() {
  if(!selectedId&&tasks.length)selectedId=tasks.find(t=>t.state==='active')?.id||tasks[0].id;
  const key=JSON.stringify(tasks)+selectedId+clarificationReplying;if(key===taskRenderKey)return;taskRenderKey=key;
  $('history-count').textContent=tasks.length;
  const history=$('history');history.replaceChildren();
  if(!tasks.length)history.append(node('p','你的导航任务将保存在这里','muted'));
  tasks.forEach(t=>{const button=node('button',t.instruction,t.id===selectedId?'active':'');button.title=t.instruction;button.append(node('small',(labels[t.status]||t.status)+' · '+new Date(t.created_at).toLocaleTimeString('zh-CN',{hour:'2-digit',minute:'2-digit'})));button.onclick=()=>{selectedId=t.id;renderTasks();drawMap();};history.append(button);});
  const task=tasks.find(t=>t.id===selectedId);
  $('task-empty').hidden=!!task;$('task-detail').hidden=!task;
  if(!task){badge('task-status','待命');return;}
  const kind=task.state==='active'?'busy':task.state==='completed'?'good':['failed','stop_failed'].includes(task.state)?'bad':'';
  badge('task-status',labels[task.status]||task.status,kind);
  $('task-instruction').textContent=task.instruction;
  const steps=$('steps');steps.replaceChildren();
  const progress=task.progress||{};
  const clarification=progress.status==='waiting_for_clarification'?progress.clarification:null;
  $('clarification-panel').hidden=!(task.state==='active'&&clarification?.request_id);
  if(clarification?.request_id){$('clarification-prompt').textContent=clarification.prompt||'Agent 正在等待补充说明。';$('clarification-answer').disabled=clarificationReplying;$('clarification-send').disabled=clarificationReplying;$('clarification-send').textContent=clarificationReplying?'正在发送…':'回复 Agent';}
  if(!progress.nodes?.length)steps.append(node('p',task.state==='active'?'Agent 正在理解指令并规划任务步骤…':'未生成可执行步骤。','muted'));
  (progress.nodes||[]).forEach((n,i)=>{let status=n.status||'pending';if(task.state!=='active'&&status==='running')status=task.state==='completed'?'passed':'interrupted';const row=node('div',undefined,'step '+status);row.append(node('span',status==='passed'?'✓':String(i+1).padStart(2,'0'),'step-number'));const body=node('div');const retrieved=n.retrieved_object;const confidence=retrieved?.source==='virtual_rgbd_vlm'&&Number.isFinite(retrieved.confidence)?` · VLM ${(retrieved.confidence*100).toFixed(0)}%`:retrieved?.retrieval_method==='clip_fast_match'?` · CLIP ${Number(retrieved.clip_similarity||0).toFixed(2)} 历史候选，待到达后复核`:retrieved?.source==='persistent_hmsg_memory'?` · 历史候选 ${retrieved.observation_count||0} 次观测，待到达后复核`:'';body.append(node('p',targetLabel(n),'step-title'),node('div',(labels[status]||status)+(n.duration_sec!==undefined?' · '+n.duration_sec.toFixed(1)+' 秒':'')+(retrieved?' · '+retrieved.center_map.slice(0,2).map(v=>v.toFixed(2)+'m').join(', ')+confidence:''),'step-note'));row.append(body);steps.append(row);});
  const targetVerified=(progress.events||[]).some(e=>e.event_type==='semantic_arrival_verified');
  const positionConfirmed=(progress.events||[]).some(e=>e.event_type==='semantic_arrival_position_confirmed');
  const arrivalResult=targetVerified?'目标已由到达后的新视角复核。':positionConfirmed?'出发前多帧定位一致，导航已到达目标接近点。':'所有步骤已完成，导航已收到到点反馈。';
  $('task-result').textContent=task.error||(task.state==='completed'?arrivalResult:task.state==='cancelled'?'任务已中止，已发送导航停止请求。':progress.validation_conclusion==='pending'?'':progress.validation_conclusion||'');
  const frames=(progress.events||[]).filter(event => event.event_type==='visual_grounding_completed' && event.payload?.frame_sha256);
  const latest=frames.at(-1)?.payload;
  $('evidence').hidden=!latest;
  if (latest && $('evidence-image').dataset.frame!==latest.frame_sha256) {
    const box=$('evidence-image');
    const rgb=node('img');
    rgb.src='/api/scene-graph/evidence/'+latest.frame_sha256;
    rgb.alt='已提交给视觉模型的机器人 RGB 帧';
    box.replaceChildren(rgb);
    box.dataset.frame=latest.frame_sha256;
    for (const detection of latest.detections||[]) {
      const [x1,y1,x2,y2]=detection.bbox;
      const marker=node('div',undefined,'detection-box');
      Object.assign(marker.style,{left:x1/6.4+'%',top:y1/4.8+'%',width:(x2-x1)/6.4+'%',height:(y2-y1)/4.8+'%'});
      marker.append(node('span',`${detection.label} ${Math.round(detection.confidence*100)}%`));
      box.append(marker);
    }
    $('evidence-info').textContent=`${latest.model||''} · ${latest.frame_id||'历史帧'} · ${latest.vlm_ms||0} ms`;
  }
  const events=$('events');events.replaceChildren();(progress.events||[]).slice(-40).reverse().forEach(e=>{const payload=e.payload||{};const evidence=payload.name?` · ${payload.name}`:payload.matches?.length?` · ${payload.matches.join('、')}`:'';const candidates=payload.object_candidates?.length?` · ${payload.object_candidates.map(item=>`${item.object_id} ${Number(item.score||0).toFixed(2)}`).join('、')}`:'';const regions=payload.view_candidates?.length?` · 区域 ${payload.view_candidates.map(item=>item.region||'未知').join('、')}`:'';const views=payload.views_checked?` · ${payload.views_checked} 个视角`:'';events.append(node('div',new Date(e.timestamp).toLocaleTimeString('zh-CN')+' · '+(eventLabels[e.event_type]||e.event_type)+(payload.target?' · '+payload.target:'')+evidence+candidates+regions+views+(payload.reason?' · '+payload.reason:'')+(payload.conclusion?' · '+payload.conclusion:'')));});
}
function drawMap() {window.holoView?.update(state);}
window.addEventListener('holo-view', async e => {
  viewMode = e.detail;
  if (viewMode === 'map' && !occupancy) {
    try { occupancy = await api('/api/sim/map'); }
    catch (error) { notice(error.message); }
  }
  renderState(false);
});
function drawOccupancy() {
  const canvas = $('geometry-map');
  if (!occupancy || canvas.hidden) return;
  const {width, height, data, origin, resolution} = occupancy;
  canvas.width = width; canvas.height = height;
  const ctx = canvas.getContext('2d'), pixels = ctx.createImageData(width,height);
  for (let i=0; i<data.length; i++) {
    const value=data[i], offset=4*((height-1-Math.floor(i/width))*width+i%width);
    const shade=value<0?100:value>50?28:228;
    pixels.data.set([shade,shade,shade,255],offset);
  }
  ctx.putImageData(pixels,0,0);
  const x = value => (value-origin.x)/resolution;
  const y = value => height-(value-origin.y)/resolution;
  if (state.path?.length) {
    ctx.beginPath();ctx.strokeStyle='#d89a27';ctx.lineWidth=2;
    state.path.forEach(([px,py],i) => i?ctx.lineTo(x(px),y(py)):ctx.moveTo(x(px),y(py)));
    ctx.stroke();
  }
  if (state.world_pose) {
    ctx.beginPath();ctx.fillStyle='#137c71';
    ctx.arc(x(state.world_pose.x),y(state.world_pose.y),3,0,2*Math.PI);ctx.fill();
  }
}
window.addEventListener('holo-state',e=>{state=e.detail;renderState(false);renderControls();});
function renderState(redraw=true) {
  badge('connection',state.connected?(state.nav_ready?'导航已就绪':'正在初始化'):'仿真未连接',state.connected&&state.nav_ready?'good':'');
  const semanticArrived=state.semantic_target&&state.last_result?.target?.startsWith('scene_object__')&&state.last_result.status===4;
  $('map-status').textContent=state.connected?(state.semantic_target&&state.target?'正在前往'+(state.semantic_target.object_name||state.semantic_target.name||'视觉目标'):semanticArrived?'已到达'+(state.semantic_target.object_name||state.semantic_target.name||'视觉目标'):state.target?'前往'+state.target:state.pose?'已定位':'等待定位'):'等待连接';
  const p=state.world_pose;
  $('pose-label').textContent=state.connected&&p?`X ${p.x.toFixed(2)} m · Y ${p.y.toFixed(2)} m`:'定位数据不可用';
  const camera=state.camera||{};
  $('camera-overlay').hidden=viewMode!=='robot';
  $('geometry-map').hidden=viewMode!=='map';
  const depthAvailable = Boolean(camera.depth_mode);
  $('ply-depth-image').hidden = !depthAvailable;
  if(viewMode==='robot'&&camera.connected&&Number(camera.timestamp)!==cameraTimestamp){
    cameraTimestamp=Number(camera.timestamp);
    const frame=encodeURIComponent(camera.episode_id ? camera.frame_id : camera.timestamp);
    $('ply-camera-image').src=`/api/sim/camera?t=${frame}`;
    if (depthAvailable) $('ply-depth-image').src=`/api/sim/camera/depth?t=${frame}`;
  }
  const renderer = camera.renderer==='gsplat_cuda' ? 'CUDA 3DGS' : camera.renderer==='cpu' ? 'CPU 3DGS' : '';
  $('camera-label').textContent=camera.connected
    ? ['机器人 RGB', renderer, camera.pose_version ? `帧 ${camera.pose_version}` : ''].filter(Boolean).join(' · ')
    : '等待相机帧';
  $('depth-label').textContent=!camera.connected ? '等待深度' : depthAvailable
    ? `光轴深度 · 有效 ${Math.round((camera.valid_depth_fraction||0)*100)}%`
    : '当前服务未发布深度图';
  if (viewMode==='map' && state.geometry_mode==='online_unknown' && Date.now()-mapRefresh>900) {
    mapRefresh=Date.now();
    api('/api/sim/map').then(map=>{occupancy=map;drawOccupancy();}).catch(()=>{});
  }
  $('map-prior').textContent=state.geometry_mode==='online_unknown'?'在线未知地图':'预建几何地图';
  drawOccupancy();
  $('updated').textContent='更新于 '+new Date().toLocaleTimeString('zh-CN');if(redraw)drawMap();
}
async function loadConfig() {
  config=await api('/api/agent/config');$('model-status').textContent=config.configured?config.model+' · 已配置':'模型尚未配置';
  if(!config.configured)notice('首次使用请点击右上角「模型设置」，连接模型后即可发送自然语言导航指令。');
  renderControls();
}
async function loadScene() {
  sceneDefinition=await api('/api/sim/scene');
  const bounds=sceneDefinition.bounds||[0,0,0,0];
  $('scene-name').textContent=sceneDefinition.name||'扫描场景仿真';
  $('scene-overline').textContent=`${sceneDefinition.point_cloud?.source||'PLY SCAN'} / LIVE 3D`;
  $('scene-size').textContent=`${(bounds[2]-bounds[0]).toFixed(1)} × ${(bounds[3]-bounds[1]).toFixed(1)} m · MAP FRAME`;
  taskRenderKey='';renderTasks();
  renderControls();
}
async function poll() {
  try {const [newTasks,newState]=await Promise.all([api('/api/agent/tasks'),api('/api/sim/state')]);tasks=newTasks;state=newState;renderTasks();renderState();renderControls();}
  catch(error){state.connected=false;renderState();renderControls();notice('无法连接控制服务：'+error.message);}
  finally{setTimeout(poll,1000);}
}
$('instruction-form').onsubmit=async event=>{event.preventDefault();const instruction=$('instruction').value.trim();if(!instruction||$('send').disabled)return;submitting=true;renderControls();try{const task=await api('/api/agent/tasks',{method:'POST',body:JSON.stringify({instruction})});selectedId=task.id;tasks.unshift({...task,status:'planning'});$('instruction').value='';notice('');renderTasks();}catch(error){notice(error.message);}finally{submitting=false;renderControls();}};
$('instruction').addEventListener('keydown',event=>{if((event.ctrlKey||event.metaKey)&&event.key==='Enter')$('instruction-form').requestSubmit();});
$('stop').onclick=async()=>{stopping=true;renderControls();try{const result=await api('/api/agent/stop',{method:'POST'});notice(result.message);tasks=await api('/api/agent/tasks');renderTasks();}catch(error){notice(error.message);}finally{stopping=false;renderControls();}};
$('clarification-form').onsubmit=async event=>{event.preventDefault();const task=tasks.find(item=>item.id===selectedId);const clarification=task?.progress?.clarification;const answer=$('clarification-answer').value.trim();if(!task||!clarification?.request_id||!answer||clarificationReplying)return;clarificationReplying=true;renderTasks();try{const response=await api(`/api/agent/tasks/${task.id}/clarification`,{method:'POST',body:JSON.stringify({request_id:clarification.request_id,answer})});$('clarification-answer').value='';notice(response.message);tasks=await api('/api/agent/tasks');renderTasks();}catch(error){notice(error.message);}finally{clarificationReplying=false;renderTasks();}};
$('settings-open').onclick=async()=>{try{await loadConfig();$('provider').value=config.provider;$('model').value=config.model;$('base-url').value=config.base_url;$('api-version').value=config.api_version;$('api-key').value='';$('api-key').placeholder=config.configured?'已配置，留空保留现有密钥':'输入 API Key';$('settings-error').textContent='';$('provider').dispatchEvent(new Event('change'));$('settings').showModal();}catch(e){notice(e.message);}};
$('provider').onchange=()=>{$('version-field').hidden=$('provider').value!=='azure';$('base-url').placeholder=$('provider').value==='azure'?'https://你的资源.openai.azure.com':'https://api.openai.com/v1（留空使用默认）';};
$('settings-close').onclick=()=>$('settings').close();
$('settings-form').onsubmit=async event=>{event.preventDefault();try{config=await api('/api/agent/config',{method:'PUT',body:JSON.stringify({provider:$('provider').value,model:$('model').value.trim(),base_url:$('base-url').value.trim(),api_key:$('api-key').value.trim(),api_version:$('api-version').value.trim()})});$('api-key').value='';$('settings').close();notice(config.configured?'模型设置已保存，可以发送导航指令。':'请填写 API Key 后再发送指令。');await loadConfig();}catch(error){$('settings-error').textContent=error.message;}};
loadConfig().catch(error=>notice(error.message));loadScene().catch(error=>notice('扫描场景配置不可用：'+error.message));poll();
