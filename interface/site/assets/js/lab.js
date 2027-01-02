const svg=document.getElementById("plot");
const slider=document.getElementById("x-input");
const xValue=document.getElementById("x-value");
const answer=document.getElementById("oracle-answer");
const caption=document.getElementById("answer-caption");
const count=document.getElementById("observation-count");
const observations=[];
const W=720,H=360,L=52,R=20,T=20,B=42;
const xmin=-3,xmax=3,ymin=-1.2,ymax=3.2;
const sx=x=>L+(x-xmin)/(xmax-xmin)*(W-L-R);
const sy=y=>H-B-(y-ymin)/(ymax-ymin)*(H-T-B);
// A fixed, deliberately transparent toy function: a sum of shifted ReLU units.
function oracle(x){return .18+0.52*Math.max(0,x+1.65)-.74*Math.max(0,x-.15)+.92*Math.max(0,x-1.25);}
function node(tag,attrs,text){const n=document.createElementNS("http://www.w3.org/2000/svg",tag);Object.entries(attrs).forEach(([k,v])=>n.setAttribute(k,v));if(text!==undefined)n.textContent=text;return n;}
function render(){
  svg.replaceChildren();
  for(let y=-1;y<=3;y++){const yy=sy(y);svg.append(node("line",{x1:L,y1:yy,x2:W-R,y2:yy,stroke:"#e5eae6","stroke-width":1}));svg.append(node("text",{x:L-12,y:yy+4,"text-anchor":"end",fill:"#87928d","font-size":11},String(y)));}
  for(let x=-3;x<=3;x++){const xx=sx(x);svg.append(node("line",{x1:xx,y1:T,x2:xx,y2:H-B,stroke:"#f0f2ef","stroke-width":1}));svg.append(node("text",{x:xx,y:H-15,"text-anchor":"middle",fill:"#87928d","font-size":11},String(x)));}
  svg.append(node("line",{x1:L,y1:H-B,x2:W-R,y2:H-B,stroke:"#9aa8a1"}));
  svg.append(node("line",{x1:L,y1:T,x2:L,y2:H-B,stroke:"#9aa8a1"}));
  let d="";for(let i=0;i<=240;i++){const x=xmin+(xmax-xmin)*i/240;d+=(i?"L":"M")+sx(x).toFixed(2)+" "+sy(oracle(x)).toFixed(2)+" ";}
  svg.append(node("path",{d,fill:"none",stroke:"#087e80","stroke-width":3,"stroke-linecap":"round","stroke-linejoin":"round"}));
  observations.forEach(o=>{svg.append(node("circle",{cx:sx(o.x),cy:sy(o.y),r:6,fill:"#e8a36e",stroke:"#fff","stroke-width":2}));});
  svg.append(node("text",{x:W-R,y:H-1,"text-anchor":"end",fill:"#6d7a74","font-size":10},"INPUT x"));
  count.textContent=observations.length+" observation"+(observations.length===1?"":"s");
}
function query(x){const y=oracle(x);observations.push({x,y});answer.textContent=y.toFixed(4);caption.textContent="f("+x.toFixed(2)+") returned "+y.toFixed(4);render();}
slider.addEventListener("input",()=>{xValue.textContent=Number(slider.value).toFixed(2);});
document.getElementById("query-button").addEventListener("click",()=>query(Number(slider.value)));
document.getElementById("sample-button").addEventListener("click",()=>{[-2.5,-1,0,1,2.5].forEach(x=>{if(!observations.some(o=>Math.abs(o.x-x)<1e-8))observations.push({x,y:oracle(x)});});const last=observations[observations.length-1];answer.textContent=last.y.toFixed(4);caption.textContent="Added spread-out observations across the input domain.";render();});
document.getElementById("reset-button").addEventListener("click",()=>{observations.length=0;answer.textContent="—";caption.textContent="Choose an input and query the function.";render();});
xValue.textContent=Number(slider.value).toFixed(2);render();