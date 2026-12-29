"use strict";
const $=id=>document.getElementById(id);
const originalLoads=["Green cab / ochre bed","White cab / black bed","Orange cab / green bed","Yellow cab / red bed","Yellow cab / black bed","Red cab / grey bed","Teal cab / rust bed","Grey cab / blue bed","White cab / red bed","Orange cab / blue bed","Blue cab / yellow bed","White cab / green bed"];
const views=["top","rear"];
const src=(view,i)=>"/static/assets/"+view+"/load-"+String(i+1).padStart(2,"0")+".jpg";
const id=i=>"LD-"+String(i+1).padStart(3,"0");
let index=0, generation=0, busy=false;
const uploads={top:null,rear:null};
let modelReady=false;
const safeText=(parent,text,tag="p",className="")=>{const e=document.createElement(tag);e.textContent=text;e.className=className;parent.append(e);return e;};
const setStatus=text=>$("status").textContent=text;
function resetOutput(){
  generation++; busy=false; $("empty").classList.remove("err"); $("run").disabled=false; $("results").hidden=true; $("results").replaceChildren(); $("empty").hidden=false;
  $("empty").textContent="Choose a method and run inference."; $("tag").textContent="Awaiting run";$("heading").textContent="Inference output";setStatus("Ready");
}
function updateSample(i){
  index=(i+originalLoads.length)%originalLoads.length;
  for(const v of views){
    if(uploads[v])URL.revokeObjectURL(uploads[v].url);
    uploads[v]=null;$(v).src=src(v,index);$("upload"+(v==="top"?"Top":"Rear")).value="";
  }
  $("subtitle").textContent=id(index)+" / "+originalLoads[index]+" / Generated demonstration images";
  $("roiTop").value=index<4?"28,18,96,80":index<8?"27,17,95,84":"25,16,95,83"; $("roiRear").value="0,0,100,100";
  [...$("list").children].forEach((b,n)=>b.setAttribute("aria-pressed",String(n===index)));
  resetOutput();
}
originalLoads.forEach((name,i)=>{
  const button=document.createElement("button");button.className="sample"; const img=new Image();img.src=src("top",i);img.alt="";
  const text=document.createElement("span");safeText(text,id(i),"small");text.append(name);button.append(img,text);button.addEventListener("click",()=>updateSample(i));$("list").append(button);
});
for(const v of views){
  $("upload"+(v==="top"?"Top":"Rear")).addEventListener("change",event=>{
    const file=event.target.files[0];
    if(uploads[v])URL.revokeObjectURL(uploads[v].url);
    uploads[v]=file?{file,url:URL.createObjectURL(file)}:null;
    $(v).src=uploads[v]?.url??src(v,index);
    $("roi"+(v==="top"?"Top":"Rear")).value="0,0,100,100";
    $("subtitle").textContent=id(index)+" / "+views.filter(key=>uploads[key]).map(key=>key+" user-provided").join(", ")+" / other selected views may be generated";
    resetOutput();
  });
}
$("prev").onclick=()=>updateSample(index-1);$("next").onclick=()=>updateSample(index+1);
$("mode").onchange=()=>{$("detectConfig").hidden=$("mode").value!=="detect";$("volumeConfig").hidden=$("mode").value!=="volume";resetOutput();};
$("synthetic").onchange=()=>{$("depthFiles").hidden=$("synthetic").checked;resetOutput();};
document.querySelectorAll("[data-preview]").forEach(b=>b.onclick=()=>openPreview($(b.dataset.preview).src,b.dataset.preview+" image"));
$("close").onclick=()=>$("viewer").close();
function openPreview(url,caption){$("large").src=url;$("caption").textContent=caption;$("viewer").showModal();}
async function api(path,form){
  const response=await fetch(path,{method:"POST",body:form});
  const json=await response.json();
  if(!response.ok)throw new Error(json.error||"Request failed.");
  return json;
}
async function refreshStatus(){
  try{const r=await fetch("/api/status");const data=await r.json();modelReady=!!data.ready;
    $("modelStatus").textContent=modelReady?"Model loaded: "+data.model+" · "+data.device.toUpperCase():"Model will load locally at first inference; first run may download weights.";
  }catch{$("modelStatus").textContent="Model server is unavailable. Start app.py.";}
}
async function detectView(v,expected){
  let file=uploads[v]?.file;
  if(!file){
    const resp=await fetch(src(v,index));
    if(!resp.ok)throw new Error("Sample image unavailable.");
    file=await resp.blob();
  }
  const img=$(v);
  await img.decode();
  if(expected!==generation)throw new Error("Selection changed.");
  const form=new FormData();form.append("image",file,uploads[v]?.file.name||v+".jpg");
  form.append("classes",$("classes").value);form.append("threshold",$("threshold").value);form.append("text_threshold",$("textThreshold").value);
  form.append("strategy",$("strategy").value);form.append("clean",String($("clean").checked));form.append("roi",$("roi"+(v==="top"?"Top":"Rear")).value);
  const data=await api("/api/detect",form);
  if(expected!==generation)throw new Error("Selection changed.");
  return {data,image:img,view:v};
}
function renderDetect(data,img,v,parent){
  const article=document.createElement("article");article.className="result-card";
  const row=document.createElement("div");row.className="row";
  safeText(row,v==="top"?"Overhead detections":"Rear-view detections","h2");
  safeText(row,data.detections.length+" regions · "+data.crop_passes+" crops · "+data.inference_seconds+" s","small");article.append(row);
  const canvas=document.createElement("canvas");canvas.width=data.image_width;canvas.height=data.image_height;
  const ctx=canvas.getContext("2d");ctx.drawImage(img,0,0,canvas.width,canvas.height);
  if(data.roi){const [l,t,r,b]=data.roi;ctx.save();ctx.strokeStyle="#f7d47c";ctx.lineWidth=Math.max(1,canvas.width/500);ctx.setLineDash([5,4]);ctx.strokeRect(l,t,r-l,b-t);ctx.restore();}
  const colors=["#52f4c2","#ffc34d","#93c7ff","#f480cf","#f5ed70","#ff8d6e"];
  const palette=new Map();
  for(const d of data.detections){
    if(!palette.has(d.label))palette.set(d.label,colors[palette.size%colors.length]);
    const col=palette.get(d.label);const [x1,y1,x2,y2]=d.box;
    const f=Math.max(10,Math.round(canvas.width/70)),line=Math.max(2,Math.round(canvas.width/350));
    const label=d.label+" "+Math.round(d.score*100)+"%";
    ctx.font="bold "+f+"px Arial";ctx.lineWidth=line;ctx.strokeStyle=col;
    ctx.strokeRect(x1,y1,x2-x1,y2-y1);
    const y=Math.max(0,y1-f-5),w=Math.min(canvas.width-x1,ctx.measureText(label).width+10);
    ctx.fillStyle=col;ctx.fillRect(x1,y,w,f+5);ctx.fillStyle="#112931";ctx.fillText(label,x1+4,y+f,w-8);
  }
  const button=document.createElement("button");button.className="image";button.setAttribute("aria-label","Enlarge "+v+" detections");button.onclick=()=>openPreview(canvas.toDataURL(),v+" model output");button.append(canvas);article.append(button);
  const summary=document.createElement("div");summary.className="summary";
  safeText(summary,data.model+" · "+data.device.toUpperCase()+" · "+data.strategy+" · "+data.scoring+" · "+(data.crop_artifacts_suppressed||0)+" crop artifacts suppressed","small");
  if(!data.detections.length)safeText(summary,"No detections at the selected thresholds. Try another category or threshold.");
  else{
    const ul=document.createElement("ul");ul.className="count-table";
    for(const [label,n] of Object.entries(data.counts)){const li=document.createElement("li");safeText(li,label,"span");safeText(li,String(n),"strong");ul.append(li);}
    summary.append(ul);
  }
  article.append(summary);parent.append(article);
}
async function runDetection(expected){
  $("heading").textContent="Real model detections";$("tag").textContent="Grounding DINO";
  const selected=$("view").value==="both"?views:[$("view").value];
  const grid=document.createElement("div");grid.className="result-grid";$("results").append(grid);
  for(const v of selected){
    if(expected!==generation)return;
    setStatus("Running "+v+" model…");
    const r=await detectView(v,expected);
    if(expected!==generation)return;
    $("results").hidden=false;$("empty").hidden=true;renderDetect(r.data,r.image,v,grid);
  }
  safeText($("results"),"Views are separate model predictions. Do not add the counts as unique physical objects.","p","muted");
  refreshStatus();
}
function tile(parent,name,value){
  const div=document.createElement("div");div.className="metric-tile";safeText(div,name,"small");safeText(div,value,"strong");parent.append(div);
}
async function runVolume(expected){
  setStatus("Integrating depth…");const form=new FormData();
  form.append("synthetic",String($("synthetic").checked));form.append("calibrated",String($("calibrated").checked));
  for(const [key,element] of [["length","length"],["width","width"],["density","density"],["min_height","height"]])form.append(key,$(element).value);
  if(!$("synthetic").checked){
    if(!$("emptyDepth").files[0]||!$("loadedDepth").files[0])throw new Error("Upload both calibrated depth PNGs first.");
    form.append("empty",$("emptyDepth").files[0]);form.append("loaded",$("loadedDepth").files[0]);
  }
  const data=await api("/api/volume",form);if(expected!==generation)return;
  $("heading").textContent="Depth-derived calculation";$("tag").textContent=data.label;
  $("empty").hidden=true;$("results").hidden=false;
  safeText($("results"),data.source==="synthetic_math_fixture"?"Synthetic depth fixture only. Geometry is computed, but this is not a truck measurement.":"User-supplied depth maps. Calibration and registration are asserted by the operator, not automatically verified.","p","mode-warn");
  const grid=document.createElement("div");grid.className="result-grid";
  for(const [name,source] of [["Loaded depth map",data.depth_map],["Positive height mask",data.height_mask]]){
    const card=document.createElement("article");card.className="result-card";const row=document.createElement("div");row.className="row";safeText(row,name,"h2");card.append(row);const im=new Image();im.src=source;im.alt=name;const b=document.createElement("button");b.className="image";b.onclick=()=>openPreview(source,name);b.append(im);card.append(b);grid.append(card);
  }
  $("results").append(grid);
  const metrics=document.createElement("div");metrics.className="metric-grid";
  tile(metrics,data.source==="synthetic_math_fixture"?"Synthetic volume":"Observed volume",data.observed_volume_m3.toFixed(2)+" m³");
  tile(metrics,"Density-derived mass",data.estimated_observed_mass_t.toFixed(2)+" t");tile(metrics,"Valid depth coverage",(100*data.coverage).toFixed(1)+"%");$("results").append(metrics);
  safeText($("results"),data.complete_coverage?"Volume integrates measured or fixture height over the calibrated footprint; voids in the pile are included.":"Incomplete coverage. The result describes observed pixels only; unobserved regions are not extrapolated.","p","muted");
}
$("run").onclick=async()=>{
  if(busy)return;busy=true; $("empty").classList.remove("err");
  const expected=++generation;
  $("run").disabled=true;$("results").replaceChildren();$("results").hidden=true;$("empty").hidden=false;$("empty").textContent="Processing…";$("tag").textContent="Running";
  try{
    if($("mode").value==="detect"){setStatus("Loading model / inferring…");await runDetection(expected);}
    else await runVolume(expected);
    if(expected===generation){setStatus("Complete");$("panel").scrollIntoView({behavior:"smooth",block:"nearest"});}
  }catch(error){
    if(expected!==generation)return;
    $("empty").textContent=error.message;$("empty").classList.add("err");$("empty").hidden=false;setStatus("Error");$("tag").textContent="No fabricated result";
  }finally{if(expected===generation){busy=false;$("run").disabled=false;}}
};
updateSample(0);refreshStatus();
