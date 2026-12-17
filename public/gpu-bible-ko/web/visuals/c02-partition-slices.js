GPUFigures.add({
  id:'c02-partition-slices',
  title:"하나의 버퍼를 자르는 두 가지 방법",
  printCaption:"오른쪽 tile을 고정하면 4~7번 칸을 선택한다. Tile 안에서 오른쪽 아래 위치를 고정하면 3번과 7번 칸을 선택한다.",
  controls:[{"label":"Tile","options":["왼쪽","오른쪽"],"initial":1},{"label":"내부 인덱스","min":0,"max":3,"initial":3}],
  height:221,
  render([t,i],{grid,text,block,line,C}){
    let svg='';
    for(let k=0;k<2;k++){
      const x=14+318*k,ink=k?C.teal:C.blue;
      svg+=text(x+146,22,k?'내부 좌표 ('+(i%2)+', '+Math.floor(i/2)+')':(t?'오른쪽':'왼쪽')+' tile',21,ink,'middle',650);
      svg+=grid(x,52,4,2,74,53,(r,c,X,Y)=>{
        const j=r+2*c,selected=k?j%4===i:Math.floor(j/4)===t;
        return block(X,Y,68,47,j,selected?ink:C.faint,selected?C.paper:C.muted,22);
      })+line(x+145,43,x+145,160,C.muted,1.5,'4 3')
        +text(x+145,189,k?'Tile마다 한 칸':'한 tile의 네 칸 전체',19,C.ink);
    }
    return {svg,note:'두 slice가 겹치는 위치는 slot '+(4*t+i)+'. 둘 다 같은 base pointer를 쓴다.'};
  }
});
