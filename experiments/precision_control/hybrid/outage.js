// A retrospective comparison. The speed and command axes are identical for the pair.
el("heading").textContent="What changes while stereo is missing?";
el("cameras").textContent="The camera strips show adjacent support, delivered frames without support and missed frames as dots, open circles and crosses. The shaded speed interval spans the eight missed observations. A vertical amber mark shows first receipt, which still has no adjacent optical speed. Each speed is the mean over the preceding 100 ms. Physical speed comes from simulated displacement and is available only in the review.";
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
