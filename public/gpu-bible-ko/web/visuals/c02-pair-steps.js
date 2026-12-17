GPUFigures.add({
  id:'c02-pair-steps',
  title:"Stride 두 개로 세 번의 이동 설명하기",
  printCaption:"네 offset 사이의 간격은 차례로 3, 5, 3이다. 가운데 이동에서는 한 쌍 안에서 세 칸 되돌아간 뒤 다음 열로 여덟 칸 전진한다.",
  controls:[{"label":"Padding","min":0,"max":2,"initial":2}],
  height:279,
  render([p],{text,block,arrow,C}){
    const d=6+p;
    let svg=text(320,19,'Thread 순서로 본 offset',20,C.ink,'middle',650);
    for(let i=0;i<4;i++){
      const x=30+i*164,color=i<2?C.blue:C.teal;
      svg+=block(x,39,88,41,(i%2)*3+(i>=2?d:0),color,C.paper,22);
      if(i<3)svg+=arrow(x+93,69,x+159,69,C.muted)
        +text(x+125,49,'+'+(i===1?d-3:3),19,i===1?C.orange:C.ink,'middle',650);
    }
    for(let c=0;c<2;c++){
      const x=159+c*238,col=c?C.teal:C.blue;
      svg+=text(x+42,115,'열 '+c,19,col,'middle',600)
        +block(x,136,84,40,c*d,col,C.paper,21)
        +block(x,225,84,40,c*d+3,col,C.paper,21)
        +arrow(x+42,181,x+42,219,col)
        +text(x+71,199,'+3',19,col);
    }
    for(let r=0;r<2;r++){
      const y=156+89*r;
      svg+=text(16,y,r?'두 번째':'첫 번째',19,C.ink,'start')
        +arrow(253,y,294,y,C.ink)+text(320,y,'+'+d,20,C.ink,'middle',650)
        +arrow(346,y,387,y,C.ink);
    }
    return {svg,note:'열마다 '+p+'칸을 padding으로 두면 다음 열의 시작 위치는 '+d+'. 가운데 이동 거리는 '+d+' − 3 = '+(d-3)+'.'};
  }
});
