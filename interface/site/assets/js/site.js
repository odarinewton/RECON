const stages = [
  {title:"Interrogate an existing model",copy:"RECON starts with a callable oracle: a model or function that accepts inputs and returns outputs. It does not need access to the original implementation. Each query is recorded, counted and associated with its provenance.",left:"Input x",core:"f(x)",right:"Observed y",takeaway:"The original model is queried, not modified."},
  {title:"Represent the observations",copy:"Inputs and outputs become explicit, typed observations. Their meaning, coordinate system, query conditions and provenance must remain visible so later stages do not silently reinterpret the data.",left:"Input + context",core:"Observation",right:"Output + record",takeaway:"Every observation carries meaning and provenance."},
  {title:"Construct relations",copy:"Where the method calls for it, observations are related through explicit relational structures. The project tests whether these relations add useful constraints; a relation graph is not assumed to improve reconstruction automatically.",left:"Observation A",core:"Relation",right:"Observation B",takeaway:"Relations are a hypothesis to test, not a guaranteed advantage."},
  {title:"Infer a candidate",copy:"Under a declared model class and assumptions, inference estimates a candidate function or parameters consistent with the collected evidence. The candidate is not claimed to contain the original model's hidden weights.",left:"Constraints",core:"Inference",right:"Candidate f̂",takeaway:"The target is behavioural agreement, not presumed weight recovery."},
  {title:"Verify independently",copy:"The candidate is compared with the original oracle on independent inputs and additional checks. RECON reports error, query use, uncertainty and failure modes. Finite verification supports a bounded claim; it cannot prove equality everywhere.",left:"Oracle f(x)",core:"Compare",right:"Candidate f̂(x)",takeaway:"A result is accepted only against stated validation criteria."}
];
const buttons=[...document.querySelectorAll("[data-stage]")];
const number=document.getElementById("detail-number");
const title=document.getElementById("detail-title");
const copy=document.getElementById("detail-copy");
const left=document.getElementById("diagram-left");
const core=document.getElementById("diagram-core");
const right=document.getElementById("diagram-right");
const takeaway=document.getElementById("detail-takeaway");
const next=document.getElementById("next-stage");
let current=0;
function showStage(index,focus=false){
  current=(index+stages.length)%stages.length;
  const s=stages[current];
  buttons.forEach((button,i)=>{const active=i===current;button.classList.toggle("active",active);button.setAttribute("aria-selected",String(active));button.tabIndex=active?0:-1;});
  number.textContent="STAGE "+String(current+1).padStart(2,"0");
  title.textContent=s.title;copy.textContent=s.copy;left.textContent=s.left;core.innerHTML=s.core+"<small>CONCEPT</small>";right.textContent=s.right;takeaway.textContent=s.takeaway;
  next.textContent=current===stages.length-1?"Back to first stage ↺":"Next stage →";
  if(focus) title.focus?.();
}
buttons.forEach((button)=>button.addEventListener("click",()=>showStage(Number(button.dataset.stage))));
buttons.forEach((button,index)=>button.addEventListener("keydown",(event)=>{
  if(event.key==="ArrowDown"||event.key==="ArrowRight"){event.preventDefault();showStage(index+1);buttons[current].focus();}
  if(event.key==="ArrowUp"||event.key==="ArrowLeft"){event.preventDefault();showStage(index-1);buttons[current].focus();}
  if(event.key==="Home"){event.preventDefault();showStage(0);buttons[0].focus();}
  if(event.key==="End"){event.preventDefault();showStage(stages.length-1);buttons[current].focus();}
}));
next.addEventListener("click",()=>showStage(current+1));
showStage(0);
