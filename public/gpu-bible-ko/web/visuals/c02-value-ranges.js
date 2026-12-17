GPUFigures.add({
  id:'c02-value-ranges',
  title:"어느 칸에 담당 thread가 두 개일까?",
  printCaption:"Value stride가 24이면 인접한 범위가 여덟 칸씩 겹친다. 마지막 24칸은 담당 thread가 없다. Stride를 32로 바꾸면 두 문제가 모두 사라진다.",
  controls:[{"label":"Value stride","options":["24","32"],"initial":0}],
  height:284,
  render([s],{text,block,rect,line,C}){
    const d=24+8*s,x=i=>97+4.1*i;
    let svg=text(12,18,'칸',18,C.muted,'start');
    for(let i=0;i<=128;i+=16)svg+=text(x(i),18,i,16,C.muted)+line(x(i),36,x(i),205,C.rule,1);
    for(let i=0;i<4;i++){
      const lo=i*d,hi=lo+31;
      svg+=text(12,57+41*i,'v = '+i,19,C.ink,'start')
        +block(x(lo),40+41*i,32*4.1,34,lo+'–'+hi,i%2?C.teal:C.blue,C.paper,19);
    }
    svg+=text(12,226,'담당 수',18,C.ink,'start');
    for(let i=0;i<128;i+=8){
      let count=0;
      for(let v=0;v<4;v++)if(i>=v*d&&i<v*d+32)count++;
      svg+=block(x(i),209,31,34,count,[C.rose,C.mint,C.sand][count],[C.red,C.teal,C.orange][count],18);
    }
    svg+=text(320,267,s?'128칸 모두 담당 thread 하나씩':'24칸 중복    ·    80칸 단독    ·    24칸 미배정',19,C.ink,'middle',600);
    return {svg,note:'아래쪽 상자는 여덟 칸씩 묶어 각 칸을 담당하는 thread 수를 보여 준다. '+(s?'24번 칸은 thread 24만 맡는다.':'24번 칸은 thread 0과 24가 함께 맡는다.')};
  }
});
