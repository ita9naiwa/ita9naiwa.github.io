GPUFigures.add({
  id:'c02-complement', full:'ch05-fig04',
  title:'Complement로 stride 2가 남긴 빈칸을 채우려면 얼마나 옮겨야 할까?',
  steps:['하나 배치','빈칸 채우기','반복'],
  controls:[], printStep:2,
  printCaption:'4:2를 한 번 배치하면 짝수 주소만 방문한다. 한 칸 옮겨 배치하면 홀수 주소가 채워진다. 이 쌍을 여덟 칸 간격으로 반복해 주소 24개를 모두 채운다.',
  height:252,
  render(_, {block,grid,text,C}, step) {
    const rows=step<2?1:3;
    let svg=text(18,22,'시작 offset',17,C.muted,'start')+text(187,22,'메모리 offset',17,C.muted,'start');
    for(let r=0;r<rows;r++){
      const y=47+52*r;
      svg+=block(20,y,61,41,8*r,C.blue,C.paper);
      if(step>0)svg+=block(87,y,61,41,8*r+1,C.teal,C.paper);
      svg+=grid(187,y,8,1,55,42,(_,c,x)=>{
        const odd=c%2;
        return block(x,y,49,41,8*r+c,!odd?C.sky:step?C.mint:C.faint,!odd?C.blue:step?C.teal:C.muted);
      });
    }
    if(step<2){
      svg+=text(187,140,'0, 2, 4, 6',23,C.blue,'start',600);
      svg+=text(187,176,step?'1, 3, 5, 7':'빈칸 네 개',23,step?C.teal:C.muted,'start',600);
    }
    svg+=text(320,226,['원소 4개  ×  stride 2','복사본 2개  ×  원소 4개','그룹 3개  ×  복사본 2개  ×  원소 4개'][step],20,C.ink,'middle',600);
    return {svg,note:['첫 복사본은 0에서 시작한다. Stride가 2라서 홀수 주소는 전부 비어 있다.','두 번째 복사본은 1에서 시작한다. 이제 처음 여덟 칸을 정확히 한 번씩 방문한다.','시작 위치 여섯 개는 0, 1, 8, 9, 16, 17이다. 이 값들이 바로 complement (2, 3):(1, 8)의 offset이다.'][step]};
  }
});
