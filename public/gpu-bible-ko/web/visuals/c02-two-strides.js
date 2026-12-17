GPUFigures.add({
  id:'c02-two-strides',
  title:"두 이미지에 나뉘어 저장된 한 행",
  printCaption:"두 번째 쌍은 첫 쌍에서 네 칸 뒤에 시작한다. 행 0에서 1번 칸에서 4번 칸으로 건너뛰는 동안 행 1의 값 두 개를 지난다.",
  controls:[{"label":"행","min":0,"max":1,"initial":0},{"label":"열","min":0,"max":3,"initial":2}],
  height:306,
  render([m,n],{text,grid,block,rect,C}){
    const off=2*m+(n%2)+4*Math.floor(n/2);
    let svg=text(12,29,'열',18,C.muted,'start')+text(12,62,'(place, pair)',18,C.muted,'start');
    for(let j=0;j<4;j++){
      const x=147+j*117+12*Math.floor(j/2),color=j<2?C.blue:C.teal;
      svg+=text(x+54,29,j,21,color,'middle',650)+text(x+54,62,'('+j%2+', '+Math.floor(j/2)+')',19,color)
        +grid(x,85,1,2,115,47,(i,_,X,Y)=>block(X,Y,109,42,2*i+j%2+4*Math.floor(j/2),i===m&&j===n?color:j<2?C.sky:C.mint,i===m&&j===n?C.paper:color,22));
    }
    for(let i=0;i<2;i++)svg+=text(12,106+i*47,'행 '+i,19,C.ink,'start',600);
    svg+=text(12,224,'Memory',18,C.muted,'start')
      +grid(147,202,8,1,60,44,(_,j,x,y)=>{
        const color=j<4?C.blue:C.teal;
        return block(x,y,54,44,j,j===off?color:j<4?C.sky:C.mint,j===off?C.paper:color,20);
      })
      +text(320,282,'Offset = 2 × '+m+' + '+n%2+' + 4 × '+Math.floor(n/2)+' = '+off,21,C.ink,'middle',600);
    return {svg,note:'각 색은 2×2 이미지 하나를 나타낸다. 한 이미지 안에서 오른쪽으로 한 칸 이동하면 1을 더한다. 다음 이미지의 같은 위치는 네 칸 뒤다.'};
  }
});
