// A retrospective comparison. The speed and command axes are identical for the pair.
el("heading").textContent="What changes while stereo is missing?";
el("cameras").textContent="The camera strips show adjacent support, delivered frames without support and missed frames as dots, open circles and crosses. The shaded speed interval spans the eight missed observations. A vertical amber mark shows first receipt, which still has no adjacent optical speed. Each speed is the mean over the preceding 100 ms. The camera timeline and faint speed curves show later events for review. Neither the future schedule nor simulated speed is available for steering.";
for(const [name,offset] of [["before",-1],["missing",7],["receipt",8]]){
  el(name).hidden=false;
  el(name).onclick=()=>{stop();clock.value=active.lost[0]+offset;update()};
}
function speedCard(i){
  return '<div class="legend" style="margin-top:14px;gap:1rem"><span class="label">Forward m/s</span>'+
    '<span><i class="key"></i>Simulated</span><span><i class="key est"></i>Estimated</span>'+
    '<span><i class="key plan"></i>Requested</span></div>'+
    '<svg id="speed'+i+'" viewBox="0 0 640 160" role="img" class="rail" aria-label="Actual and estimated speed, requests and missed exposures"></svg>';
}
function speedPlot(r,t){
  const values=active.runs.flatMap(k=>[...k.motion.request,...k.motion.actual,...k.motion.estimate]);
  const low=Math.min(0,Math.floor(4*Math.min(...values))/4);
  const high=Math.max(1,Math.ceil(4*Math.max(...values))/4);
  const x=i=>10+i*620/82, y=v=>127-110*(v-low)/(high-low);
  const start=x(active.lost[0]-1), end=x(active.lost[7]), resume=x(active.lost[7]+1);
  let svg='<rect x="'+start+'" y="5" width="'+(end-start)+'" height="123" fill="#faebd6"/>';
  for(let j=low;j<=high;j+=0.25) svg+=line(10,y(j),630,y(j),j===0?"#9aafac":"#dce7e5",1);
  for(let j of [0,20,40,60,80]){
    svg+=line(x(j),128,x(j),134,colors.slate);
    svg+='<text x="'+x(j)+'" y="151" font-size="13" text-anchor="middle" fill="'+colors.slate+'">'+j/10+' s</text>';
  }
  for(const [name,color,width,dash] of [["request",colors.slate,2,"2 4"],["actual",colors.teal,3,"none"],["estimate",colors.amber,2.5,"6 4"]]){
    const values=r.motion[name];
    function path(start,last,opacity){
      if(last<=start) return "";
      const points=values.slice(start,last+1).map((v,k)=>x(start+k)+","+y(v)).join(" ");
      return '<polyline points="'+points+'" fill="none" stroke="'+color+'" stroke-width="'+width+'" stroke-linejoin="round" opacity="'+opacity+'" stroke-dasharray="'+dash+'"/>';
    }
    svg+=path(1,t,1)+path(Math.max(1,t),82,0.32);
    if(t) svg+=circle(x(t),y(values[t]),4,color,"white");
  }
  svg+=line(resume,4,resume,129,colors.amber,1.5)+line(x(t),4,x(t),129,colors.ink,1.6);
  for(const v of [0,high/2,high]){
    if(v!==0 && v!==high && high%1!==0) continue;
    svg+='<text x="16" y="'+(y(v)-4)+'" font-size="12" stroke="white" stroke-width="3" paint-order="stroke" fill="'+colors.slate+'">'+v+'</text>';
  }
  return svg;
}
function showOutage(r,i,t){
  const k=active.lost[0], receipt=k+8, m=r.motion;
  el("speed"+i).innerHTML=speedPlot(r,t);
  let label="";
  if(!t) label="Launch · First decision at rest";
  else if(t===receipt){
    const reason={H:"Held",N:"Native prior",X:"Expired",O:"Out of range",W:"Weak match",I:"Alignment failed",U:"Fit rejected",D:"Conflicting offsets",A:"Position adjusted",C:"Adjustment capped"};
    label="First pair back · "+reason[m.code]+("AC".includes(m.code)?" "+mm(m.jump):"");
  } else if(k<=t && t<receipt) label="Gap · "+(m.forecast[t]==="1"?"Lag and gyro forecast":"Native prior");
  else label=r.support[t]==="1"?"Adjacent stereo":"Camera without adjacent support";
  if(r.outcome.hold_ms!==null && r.outcome.hold_ms<=t*100) label+=" · Hold active";
  else if(t>=72) label+=" · Coast";
  el("sample"+i).textContent=label;
  el("velocity"+i).textContent=t?"Forward speed "+m.estimate[t].toFixed(3)+" m/s estimated · "+m.actual[t].toFixed(3)+" m/s simulated":"No completed speed interval";
}
function bankPlot(g,side,name,maximum){
  const text=(x,y,s,align="middle")=>'<text x="'+x+'" y="'+y+'" text-anchor="'+align+'" fill="#47606b" font-size="12">'+s+'</text>';
  const description=name+" side, fitted mean delay "+Math.round(side.mean_delay_ms)+" ms and response "+Math.round(side.mean_response_ms)+" ms";
  let svg='<svg viewBox="0 0 384 323" role="img" aria-label="'+description+'">';
  svg+=text(65,13,"Response time (ms)","start")+text(212,316,"Delay (ms)");
  for(let i=0;i<11;i++){
    const y=24+i*23;
    svg+=text(54,y+15,g.response_ms[i],"end");
    for(let j=0;j<11;j++){
      const x=65+j*27, p=side.weight[i][j], f=Math.sqrt(p/maximum);
      const color=[232,242,239].map((a,k)=>Math.round(a+f*([0,87,85][k]-a)));
      const title=g.delay_ms[j]+" ms delay, "+g.response_ms[i]+" ms response, "+(100*p).toFixed(2)+"% weight";
      svg+='<rect x="'+x+'" y="'+y+'" width="26" height="22" rx="2" fill="rgb('+color.join(",")+')"><title>'+title+'</title></rect>';
      if(!i) svg+=text(x+13,293,g.delay_ms[j]);
    }
  }
  return '<div><h3>'+name+' side</h3><small>Weighted mean · '+Math.round(side.mean_delay_ms)+' ms delay · '+Math.round(side.mean_response_ms)+' ms response</small>'+svg+'</svg></div>';
}
function showModel(scene,t){
  const view=el("explanation"), info=scene.inference, start=scene.lost[0], end=scene.lost[7]+1;
  const when=k=>(k/10).toFixed(1)+" s";
  view.hidden=false;
  let html='<div class="eyebrow">Hybrid · Inside the estimate</div>';
  if(t<start){
    html+='<h2>No outage forecast yet</h2><p>The rover can compare consecutive camera pairs as they arrive and use gyro observations and requests already sent. It does not know when the images will stop or return. The two response grids appear only when a missing pair triggers a fit.</p>';
  } else {
    const title=t<end?"Estimating speed with no new image":t===end?"Position can change before camera speed returns":"Reviewing the completed outage";
    html+='<h2>'+title+'</h2><p>';
    if(t<end) html+='No new stereo image reveals forward motion. The forecast uses each completed request and measured turn. It has no information about when imagery will resume.';
    else if(t===end) html+='One image pair is back. It can help register displacement from the earlier pair. There are still no consecutive pairs to measure this interval’s speed.';
    else html+='Consecutive image pairs are available again. The grids below preserve the earlier fit for inspection. The outage forecast has stopped.';
    html+=' The simulator’s actual position and speed are withheld throughout the drive.</p>';
    if(!info.grid) html+='<p><strong>No forecast was used.</strong> '+(info.eligible?"The independent hold had already inhibited updates.":"The recent camera history did not support a prediction.")+'</p>';
    else {
      const g=info.grid, top=Math.max(...g.left.weight.flat(),...g.right.weight.flat());
      const rows=info.updates.filter(z=>z.ms<=100*t);
      html+='<p>The fit uses measurements through <strong>'+when(start-1)+'</strong>. Each square is one possible combination of command delay and response time. Darker squares fit the recent motion better. Each side has 121 choices. Their weights stay fixed during the gap.</p>';
      html+='<div class="banks">'+bankPlot(g,g.left,"Left",top)+bankPlot(g,g.right,"Right",top)+'</div>';
      html+='<small>Shared square-root shade scale from 0 to '+(100*top).toFixed(1)+'% weight. Each grid sums to 100%. The weights describe the fit and cannot establish the motor’s true parameters.</small>';
      html+='<p>If one side is less certain, observing a turn can also change the estimated forward speed. The turn effect uses all gyro readings since loss. The used speed stays within 0.30 m/s of the native estimate. All columns except time and turn rate are in m/s.</p>';
      html+='<div class="table"><table><thead><tr><th>Time</th><th>Request</th><th>Native</th><th>Delay fit</th><th>Turn (rad/s)</th><th>Turn effect</th><th>Used</th></tr></thead><tbody>';
      for(const z of rows){
        html+='<tr class="'+(z.ms===100*t?"latest":"")+'"><th scope="row">'+when(z.ms/100)+'</th>';
        for(const v of [z.request_mps,z.native_mps,z.identified_mps,z.turn_radps,z.delta_mps,z.used_mps]) html+='<td>'+v.toFixed(3)+'</td>';
        html+='</tr>';
      }
      html+='</tbody></table></div>';
      if(rows.some(z=>z.capped)) html+='<p>The 0.30 m/s limit applied on at least one displayed interval.</p>';
    }
  }
  view.innerHTML=html;
}
