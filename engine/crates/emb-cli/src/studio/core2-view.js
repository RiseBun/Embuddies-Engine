'use strict';
// Positions and orientations come from Core 2. The viewer only tessellates
// local primitives and applies the recorded frame transforms.
function makeViewport(canvas) {
  const gl=canvas.getContext('webgl2',{antialias:true,alpha:false});
  if(!gl) throw Error('WebGL 2 unavailable');
  const program=gl.createProgram();
  function shader(type,src){
    const s=gl.createShader(type);gl.shaderSource(s,src);gl.compileShader(s);
    if(!gl.getShaderParameter(s,gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(s));
    gl.attachShader(program,s);gl.deleteShader(s);
  }
  shader(gl.VERTEX_SHADER,`#version 300 es
  layout(location=0) in vec3 point;
  layout(location=1) in vec3 normal;
  uniform vec4 bodyQ,localQ;
  uniform vec3 bodyP,localP,center,right,up,eye;
  uniform float radius,aspect;
  out vec3 n,world;
  vec3 rot(vec4 q,vec3 v){return v+2.*cross(q.yzw,cross(q.yzw,v)+q.x*v);}
  void main(){
    world=bodyP+rot(bodyQ,localP+rot(localQ,point));
    n=rot(bodyQ,rot(localQ,normal));
    vec3 v=(world-center)/radius;
    gl_Position=vec4(dot(v,right)/aspect,dot(v,up),-dot(v,eye)/30.,1.);
  }`);
  shader(gl.FRAGMENT_SHADER,`#version 300 es
  precision highp float;
  uniform vec3 color,eye;
  uniform float grid;
  in vec3 n,world;
  out vec4 frag;
  void main(){
    if(grid>0.){
      vec2 p=world.xy/grid;
      vec2 edge=abs(fract(p-.5)-.5)/max(fwidth(p),vec2(.001));
      float t=1.-min(min(edge.x,edge.y),1.);
      frag=vec4(mix(vec3(.075,.098,.126),vec3(.17,.225,.27),t),1.);
    }else{
      vec3 N=normalize(n),L=normalize(vec3(-.4,-.5,1.));
      float diffuse=max(dot(N,L),0.);
      float spec=pow(max(dot(N,normalize(eye+L)),0.),38.);
      float rim=pow(1.-abs(dot(N,eye)),3.);
      frag=vec4(color*(.34+.68*diffuse)+vec3(.4)*spec+vec3(.13,.18,.19)*rim,1.);
    }
  }`);
  gl.linkProgram(program);
  if(!gl.getProgramParameter(program,gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(program));
  gl.useProgram(program);gl.enable(gl.DEPTH_TEST);gl.clearColor(.06,.081,.105,1);
  const uniforms={};
  for(const k of ['bodyP','bodyQ','localP','localQ','color','eye','up','right','center','radius','aspect','grid'])
    uniforms[k]=gl.getUniformLocation(program,k);
  const identity=[1,0,0,0],zero=[0,0,0];
  function build(g){
    const data=[],s=g.size;
    function quad(a,b,c,d){for(const p of [a,b,c,a,c,d]) data.push(...p)}
    if(g.kind==='box'){
      for(let i=0;i<3;i++)for(const sign of [-1,1]){
        const corner=(a,b)=>{
          const p=[0,0,0],n=[0,0,0]; n[i]=sign;p[i]=s[i]*sign;
          p[(i+1)%3]=a*s[(i+1)%3];p[(i+2)%3]=b*s[(i+2)%3];return [...p,...n];
        };
        quad(corner(-1,-1),corner(1,-1),corner(1,1),corner(-1,1));
      }
    }else{
      const ring=(a,t)=>{
        const x=Math.cos(a),y=Math.sin(a),z=Math.sin(t),r=Math.cos(t);
        if(g.kind==='cylinder') return [s[0]*x,s[0]*y,t*s[1],x,y,0];
        if(g.kind==='ellipsoid')return [s[0]*x*r,s[1]*y*r,s[2]*z,x*r/s[0],y*r/s[1],z/s[2]];
        const cap=g.kind==='capsule'?(t<0?-s[1]:s[1]):0;
        return [s[0]*x*r,s[0]*y*r,s[0]*z+cap,x*r,y*r,z];
      };
      for(let i=0;i<40;i++){
        const a=i*Math.PI/20,b=(i+1)*Math.PI/20;
        if(g.kind==='cylinder'){
          quad(ring(a,-1),ring(b,-1),ring(b,1),ring(a,1));
          for(const sign of [-1,1])for(const v of [null,a,b])
            data.push(...(v===null?[0,0,s[1]*sign]:ring(v,sign).slice(0,3)),0,0,sign);
        }else for(let j=-12;j<12;j++){
          const x=j*Math.PI/24,y=(j+1)*Math.PI/24;
          if(g.kind==='capsule'&&j===-1){
            quad(ring(a,x),ring(b,x),ring(b,-1e-9),ring(a,-1e-9));
            quad(ring(a,-1e-9),ring(b,-1e-9),ring(b,0),ring(a,0));
          }else quad(ring(a,x),ring(b,x),ring(b,y),ring(a,y));
        }
      }
    }
    const buf=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,buf);
    gl.bufferData(gl.ARRAY_BUFFER,new Float32Array(data),gl.STATIC_DRAW);
    return {...g,buf,count:data.length/6};
  }
  let yaw=-1.12,pitch=.45,radius=1,center=zero,items=[],frames=[],index=0,grid;
  function paint(){
    if(!frames.length)return;
    const w=Math.round(canvas.clientWidth*devicePixelRatio),h=Math.round(canvas.clientHeight*devicePixelRatio);
    if(!w||!h)return;
    if(canvas.width!==w||canvas.height!==h){canvas.width=w;canvas.height=h}
    gl.viewport(0,0,w,h);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
    const x=Math.cos(yaw),y=Math.sin(yaw),s=Math.sin(pitch),c=Math.cos(pitch);
    gl.uniform3fv(uniforms.right,[-y,x,0]);gl.uniform3fv(uniforms.up,[-x*s,-y*s,c]);
    gl.uniform3fv(uniforms.eye,[x*c,y*c,s]);gl.uniform3fv(uniforms.center,center);
    gl.uniform1f(uniforms.radius,radius);gl.uniform1f(uniforms.aspect,w/h);
    for(const item of items){
      const [p,q]=frames[index][item.body];
      gl.uniform3fv(uniforms.bodyP,p);gl.uniform4fv(uniforms.bodyQ,q);
      gl.uniform3fv(uniforms.localP,item.pos);gl.uniform4fv(uniforms.localQ,item.quat);
      gl.uniform3fv(uniforms.color,item.rgba.slice(0,3));
      gl.uniform1f(uniforms.grid,item.body===0?grid:0);
      gl.bindBuffer(gl.ARRAY_BUFFER,item.buf);
      for(let i=0;i<2;i++){gl.enableVertexAttribArray(i);gl.vertexAttribPointer(i,3,gl.FLOAT,false,24,12*i)}
      gl.drawArrays(gl.TRIANGLES,0,item.count);
      if(item.body===0)gl.clear(gl.DEPTH_BUFFER_BIT);
    }
    canvas.dataset.frame=String(index);
  }
  function load(r){
    for(const m of items)gl.deleteBuffer(m.buf);items=[];index=0;frames=r.poses;
    if(!frames.length){gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);return}
    const parts=r.visuals.slice();
    r.bodies.forEach((b,i)=>{
      if(i===0||parts.some(g=>g.body===i))return;
      const sum=b.inertia.reduce((a,x)=>a+x,0);
      const size=b.inertia.map(x=>Math.max(.001,Math.sqrt(Math.max(0,1.5*(sum-2*x)/b.mass))));
      parts.push({body:i,pos:b.ipos,quat:b.iquat,kind:'box',size,rgba:[.55,.68,.75,1]});
    });
    const lo=[Infinity,Infinity,Infinity],hi=lo.map(x=>-x);
    for(const frame of frames)for(const g of parts){
      const [pos,[w,x,y,z]]=frame[g.body], [a,b,c]=g.pos;
      const tx=2*(y*c-z*b),ty=2*(z*a-x*c),tz=2*(x*b-y*a);
      const p=[pos[0]+a+w*tx+y*tz-z*ty,pos[1]+b+w*ty+z*tx-x*tz,pos[2]+c+w*tz+x*ty-y*tx];
      const extent=g.kind==='capsule'?g.size[0]+g.size[1]:Math.hypot(...g.size);
      for(let i=0;i<3;i++){lo[i]=Math.min(lo[i],p[i]-extent);hi[i]=Math.max(hi[i],p[i]+extent)}
    }
    center=hi.map((x,i)=>(x+lo[i])/2);radius=Math.max(.01,...hi.map((x,i)=>(x-lo[i])*.62));
    grid=Math.pow(10,Math.floor(Math.log10(radius)))/2;
    items=[build({body:0,kind:'box',pos:[center[0],center[1],0],quat:identity,size:[radius*8,radius*8,.00001],rgba:zero}),...parts.map(build)];
    paint();
  }
  canvas.onpointerdown=e=>canvas.setPointerCapture(e.pointerId);
  canvas.onpointermove=e=>{if(canvas.hasPointerCapture(e.pointerId)){
    yaw-=e.movementX*.009;pitch=Math.max(-1.52,Math.min(1.52,pitch+e.movementY*.009));paint()
  }};
  canvas.onwheel=e=>{e.preventDefault();radius=Math.max(1e-5,Math.min(1e5,radius*Math.exp(e.deltaY*.001)));paint()};
  new ResizeObserver(paint).observe(canvas);
  return {load,seek(i){index=i;paint()}};
}
