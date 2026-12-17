GPUFigures.add({
  id:'c02-pair-coverage',
  title:"쌍 사이의 빈칸 채우기",
  printCaption:"0, 2, 4에서 복사본을 시작하면 여섯 칸짜리 그룹 두 개가 모두 찬다. 각 복사본은 원소 한 쌍을 읽고 여섯 칸 뒤에서 한 쌍을 더 읽는다.",
  controls:[{"label":"복사본 수","options":["1","2","3"],"initial":2}],
  height:248,
  render([k],{text,grid,block,line,C}){
    let svg=text(16,20,'Slot',18,C.muted,'start');
    const colors=[C.blue,C.teal,C.purple];
    for(let j=0;j<12;j++)svg+=text(124+j*44,20,j,18,C.muted);
    for(let r=0;r<3;r++){
      svg+=text(16,61+r*44,'시작 '+2*r,18,r<=k?colors[r]:C.muted,'start',600);
      svg+=grid(104,42+r*44,12,1,44,38,(_,j,x,y)=>{
        const on=r<=k&&Math.floor((j%6)/2)===r;
        return block(x,y,40,37,on?j:'',on?colors[r]:C.faint,C.paper,18);
      });
    }
    svg+=text(16,213,'전체 읽기',18,C.ink,'start',600)
      +grid(104,193,12,1,44,40,(_,j,x,y)=>{
        const r=Math.floor((j%6)/2);
        return block(x,y,40,40,j,r<=k?colors[r]:C.faint,r<=k?C.paper:C.muted,18);
      })+line(366,36,366,238,C.ink,1.5,'4 3');
    return {svg,note:(k+1)*4+'칸을 채웠다(처음 12칸 기준). '+(k<2?'다음 빈칸의 시작 위치는 '+(2*k+2)+'.':'12번 칸부터 같은 패턴을 반복하면 행의 나머지 절반도 채울 수 있다.')};
  }
});
