// Live, wrist-local geometry fit. All surface queries use the current relative transform.
const digitRoots=[48,53,58,63,43];
const active=[], digitOf=[], segment=[], palm=[];
D.joint.forEach((j,i)=>{
 const k=digitRoots.findIndex(r=>j>=r&&j<r+3);
 if(k>=0){active.push(i);digitOf[i]=k;segment[i]=j-digitRoots[k]}
 else if(j>=42)palm.push(i);
});
const sampleIds=active.filter((_,i)=>i%3===0);
const sparse=Array.from({length:fixed.length/3},()=>[]);
for(let i=0;i<bind.length;i+=6)sparse[bind[i]].push(i);
const links=new Float32Array(sampleIds.flatMap(i=>sparse[i].flatMap(k=>Array.from(bind.subarray(k,k+6)))));
function geometryQuery(t,canonical=false,R=handR,wrist=zero){
 const f=object.field;
 f.sdf??=new Int8Array(Uint8Array.from(atob(f.values),c=>c.charCodeAt(0)).buffer);
 const inv=canonical?eye:transpose(objectR),relative=canonical?eye:mm(inv,R);
 const shift=add(object.target,sub(rows(inv,sub(wrist,t)),rows(relative,object.target)));
 const M=mm(f.Q,relative).flat().map(x=>x/f.step);
 const B=mul(sub(rows(f.Q,shift),f.origin),1/f.step);
 const [nx,ny,nz]=f.shape,N=ny*nz,S=f.sdf;
 function distance(x,y,z){
  let a=M[0]*x+M[1]*y+M[2]*z+B[0],b=M[3]*x+M[4]*y+M[5]*z+B[1],c=M[6]*x+M[7]*y+M[8]*z+B[2];
  let extra=0;
  if(a<0||b<0||c<0||a>=nx-1||b>=ny-1||c>=nz-1){
   const dx=Math.max(-a,0,a-nx+1),dy=Math.max(-b,0,b-ny+1),dz=Math.max(-c,0,c-nz+1);
   extra=Math.sqrt(dx*dx+dy*dy+dz*dz)*f.step*1000;
   a=Math.max(0,Math.min(nx-1.001,a));b=Math.max(0,Math.min(ny-1.001,b));c=Math.max(0,Math.min(nz-1.001,c));
  }
  const i=a|0,j=b|0,k=c|0,m=i*N+j*nz+k;
  a-=i;b-=j;c-=k;
  return extra+.25*((1-a)*((1-b)*((1-c)*S[m]+c*S[m+1])+b*((1-c)*S[m+nz]+c*S[m+nz+1]))+
    a*((1-b)*((1-c)*S[m+N]+c*S[m+N+1])+b*((1-c)*S[m+N+nz]+c*S[m+N+nz+1])));
 }
 // Distance from a small set of locations spanning the space enclosed by the fingers.
 let gap=Infinity;
 for(const x of [-.055,-.085,-.115,-.145])for(const y of [-.034,-.064,-.094])for(const z of [-.032,0,.032]){
  const p=add(rows(relative,[x,y,z]),shift);
  gap=Math.min(gap,Math.sqrt(nearest(object.cloudData,...p,0,object.cloudData.length/3,0,.01))*1000);
 }
 return {distance,gap};
}
const wide=[2,4,37,0,0,42,0,0,25, 0,2,40,0,0,47,0,0,25, 0,-2,37,0,0,47,0,0,27, 0,-7,34,0,0,45,0,0,28, 12,15,52,35,-28,35,20,25,6].map(x=>x*Math.PI/180);
const priors=[wide,wide.slice(0,36).concat([14,12,44,35,-16,35,20,25,19].map(x=>x*Math.PI/180)),...D.objects.map(o=>o.goal)];
function evaluateGrip(candidate,query,initial,full=false){
 const bones={},v=skin(candidate,full?bind:links,bones);
 const gap=[200,200,200,200,200],distal=gap.slice(),pen=[0,0,0,0,0];
 for(const i of full?active:sampleIds){
  const d=digitOf[i],k=3*i;
  const a=query.distance(v[k],v[k+1],v[k+2]);
  if(a<gap[d])gap[d]=a;
  if(segment[i]>0&&a<distal[d])distal[d]=a;
  let extra=0;
  if(a<0)pen[d]+=a*a;
 }
 let palmGap=100;
 if(full)for(const i of palm)palmGap=Math.min(palmGap,query.distance(v[i*3],v[i*3+1],v[i*3+2]));
 const costs=gap.map((g,d)=>{
  let c=0;
  for(let i=d*9;i<d*9+9;i++)c+=(candidate[i]-initial[i])**2*(i%3===2?4:11);
  const h=distal[d];
  c+=Math.min(280,Math.max(0,h-.6)**2)*(d===4?1.9:1)+16*Math.min(0,g-.25)**2+.5*pen[d];
  if(d===4){
   const joint=bones.P[3];
   const tip=bones.P[4];
   c+=Math.max(0,70+joint[1]*1000)*.9+Math.max(0,80+tip[1]*1000)*.8;
  }
  return c;
 });
 // Resist interpenetration between adjacent digits and the thumb.
 const P=bones.P;
 for(let d=0;d<4;d++)for(const other of d===3?[4]:[d+1,4]){
  let near=Infinity;
  for(let i=2;i<=6;i++)for(let j=2;j<=6;j++){
   const u=digitRoots[d]-42+(i>>1),v=digitRoots[other]-42+(j>>1);
   const a=i%2?mul(add(P[u],P[u+1]),.5):P[u],b=j%2?mul(add(P[v],P[v+1]),.5):P[v];
   near=Math.min(near,Math.hypot(a[0]-b[0],a[1]-b[1],a[2]-b[2])*1000);
  }
  const penalty=Math.max(0,19-near)**2*4;
  costs[d]+=penalty;costs[other]+=penalty;
 }
 for(let d=0;d<3;d++){
  const a=P[digitRoots[d]-41],b=P[digitRoots[d+1]-41];
  const spread=Math.max(0,19-(a[2]-b[2])*1000);
  costs[d]+=spread*spread*6;costs[d+1]+=spread*spread*6;
 }
 return {costs,gap,distal,palmGap,total:costs.reduce((a,b)=>a+b)};
}
function fitSurface(query,initial){
 // Compare the actual field at the skin with its reference profile.
 const reference=evaluateGrip(object.goal,query,object.goal,true);
 if(!object.profile)object.profile=evaluateGrip(object.goal,geometryQuery([0,0,0],true),object.goal,true);
 const delta=Math.max(...reference.gap.map((g,i)=>Math.abs(Math.min(6,g)-Math.min(6,object.profile.gap[i]))),Math.max(0,object.profile.palmGap-reference.palmGap-2));
 if(delta<.85)return {pose:object.goal,...reference};
 // The same set of postures is available at every location on every mesh.
 let best=initial,report=evaluateGrip(initial,query,initial);
 for(const seed of [D.open,...priors,...[initial,D.open,...priors].map(p=>p.slice(0,36).concat(wide.slice(36)))]){
  const r=evaluateGrip(seed,query,initial);
  if(r.total<report.total){best=seed;report=r}
 }
 best=best.slice();
 for(const size of [.205,.106,.055,.026,.012]){
  const full=size<=.026;
  report=evaluateGrip(best,query,initial,full);
  for(const axis of [2,1,5,0,8,4]){
   const base=best.slice(),cost=report.costs.slice();
   for(const sign of [-1,1]){
    const trial=base.slice();
    for(let d=0;d<5;d++){
     const k=d*9+axis;
     const delta=size*sign*(d===4||axis%3===2?1:.53);
     trial[k]=Math.min(d===4?1.32:axis%3===2?1.72:.48,Math.max(d===4?-1.2:axis%3===2?-.12:-.48,base[k]+delta));
     if(d<4&&axis===1)trial[k]=Math.max(wide[k]-.10,Math.min(wide[k]+.10,trial[k]));
    }
    const r=evaluateGrip(trial,query,initial,full);
    for(let d=0;d<5;d++)if(r.costs[d]<cost[d]){
     best[9*d+axis]=trial[9*d+axis];cost[d]=r.costs[d];
    }
   }
   report=evaluateGrip(best,query,initial,full);
  }
 }
 return {pose:best,...evaluateGrip(best,query,initial,true)};
}
