GPUFigures.add({
  id:'c02-storage-orders',
  title:"저장 순서가 다를 때 한 원소 복사하기",
  printCaption:"값 17은 여전히 행 2, 열 1에 있다. 입력의 열 1은 4번 칸, 출력의 행 2는 6번 칸에서 시작한다.",
  controls:[{"label":"행","min":0,"max":3,"initial":2},{"label":"열","min":0,"max":2,"initial":1}],
  height:311,
  render([r,c],{grid,text,block,arrow,C}){
    let svg='';
    for(const [x,src,color,tint] of [[21,true,C.blue,C.sky],[361,false,C.teal,C.mint]]){
      svg+=text(x+128,20,src?'입력 · column-major':'출력 · row-major',21,color,'middle',700);
      svg+=grid(x,45,3,4,88,46,(i,j,X,Y)=>{
        const selected=i===r&&j===c, run=src?j===c:i===r;
        return block(X,Y,82,40,src?i+4*j:3*i+j,selected?color:run?tint:C.faint,selected?C.paper:run?color:C.muted,22);
      });
      const formula=src?r+' + 4 × '+c+' = '+(r+4*c):'3 × '+r+' + '+c+' = '+(3*r+c);
      svg+=text(x+128,253,formula,22,color,'middle',600);
    }
    svg+=arrow(292,65+r*46,350,65+r*46,C.ink,3)
      +text(320,292,'좌표 ('+r+', '+c+')     ·     읽기 위치 '+(r+4*c)+'     →     쓰기 위치 '+(3*r+c),20,C.ink);
    return {svg,note:'색칠한 열은 연속된 입력 네 개를, 색칠한 행은 연속된 출력 세 개를 담는다.'};
  }
});
