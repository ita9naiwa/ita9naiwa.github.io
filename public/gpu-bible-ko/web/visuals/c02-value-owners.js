GPUFigures.add({
  id:'c02-value-owners',
  title:"공유한 tile에서 네 값 읽기",
  printCaption:"Thread 0은 행 0의 네 칸을 맡는다. Block (1,2)에서 이 칸들의 원본 행렬 offset은 132, 140, 164, 172다.",
  controls:[{"label":"Thread","min":0,"max":7,"initial":0}],
  height:310,
  render([t],{grid,text,block,C}){
    const m=Math.floor(t/2),n=2*(t%2);
    let svg=text(13,20,'담당',19,C.ink,'start',600);
    for(let c=0;c<8;c++)svg+=text(141+c*64,20,c,18,C.muted);
    for(let r=0;r<4;r++)svg+=text(13,58+r*39,'행 '+r,18,C.muted,'start');
    svg+=grid(112,41,8,4,64,39,(r,c,x,y)=>{
      const owner=2*r+Math.floor(c/2)%2;
      return block(x,y,58,34,owner,owner===t?C.blue:owner%2?C.mint:C.sky,owner===t?C.paper:owner%2?C.teal:C.blue,20);
    });
    svg+=text(13,224,'내부 인덱스',19,C.blue,'start',600)+text(13,274,'원본 offset',19,C.teal,'start',600);
    for(let v=0;v<4;v++){
      const c=n+v%2+4*Math.floor(v/2);
      svg+=block(173+114*v,205,105,39,m+4*c,C.sky,C.blue,20)
        +block(173+114*v,255,105,39,132+m+8*c,C.mint,C.teal,20);
    }
    return {svg,note:'Thread '+t+'의 시작 좌표는 ('+m+', '+n+'). 한 열 옮길 때 내부 인덱스는 4씩, 원본 offset은 8씩 늘어난다.'};
  }
});
