GPUFigures.add({
  id:'c02-colex',
  title:'인덱스 7의 좌표는 왜 (1, 2)일까?',
  controls:[{label:'Index',min:0,max:11,initial:7}],
  printCaption:'Shape (3, 4)에서 연속한 colex 인덱스 세 개가 한 열을 채운다. 7을 3으로 나눈 몫 2가 열 번호이고 나머지 1이 행 번호다.',
  height:235,
  render([i], {block,text,grid,arrow,C}) {
    const r=i%3,c=Math.floor(i/3);
    let svg=text(147,23,'Shape (3, 4)',18,C.muted);
    svg+=grid(20,55,4,3,65,52,(m,n,x,y)=>{
      const j=3*n+m;
      return block(x,y,60,47,j,j===i?C.blue:n===c?C.sky:C.faint,j===i?C.paper:n===c?C.blue:C.muted,21);
    });
    svg+=arrow(50+65*c,36,50+65*c,52,C.blue);
    svg+=arrow(306,78+52*r,282,78+52*r,C.orange);
    svg+=text(340,48,i+' = 3 × '+c+' + '+r,26,C.ink,'start',700);
    svg+=text(340,99,'몫',17,C.muted,'start');
    svg+=text(600,99,'열 '+c,20,C.blue,'end',600);
    svg+=text(340,136,'나머지',17,C.muted,'start');
    svg+=text(600,136,'행 '+r,20,C.orange,'end',600);
    svg+=block(340,166,260,49,'(m, n) = ('+r+', '+c+')',C.sky,C.blue,21);
    return {svg,note:'첫 좌표가 가장 빨리 변한다. 격자에는 인덱스 순서만 표시했다. 메모리 offset은 나중에 stride를 지정해야 정해진다.'};
  }
});
