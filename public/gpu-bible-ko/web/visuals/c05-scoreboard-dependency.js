GPUFigures.add({
  id: 'c05-scoreboard-dependency',
  title: '어느 명령어가 x를 기다려야 할까?',
  printCaption: 'Warp는 load 도중에도 다음 주소를 계산할 수 있다. 덧셈에는 x가 필요하다. 이 예에서 warp는 시점 2에 덧셈에 도달하고 6까지 기다린다.',
  controls: [{label: 'x 준비 시점', min: 2, max: 8, initial: 6}],
  height: 306,
  render([ready], {rect,block,text,line,arrow,C}) {
    const x=t=>242+43*t;
    let svg=text(12,23,'명령어',18,C.muted,'start',600)+text(242,23,'예시 시간 단위',18,C.muted,'start',600);
    for(let t=0;t<=9;t++){
      svg+=text(x(t),58,t,18,C.ink)+line(x(t),76,x(t),253,C.rule,1,'4 3');
    }
    const names=['x = input[i]', 'next = i + stride', 'sum = sum + x'];
    for(let i=0;i<3;i++)svg+=text(12,103+i*62,names[i],19,C.ink,'start',550,true);
    svg+=block(x(0),83,ready*43,40,'x 읽기',C.sky,C.blue,19)
      +rect(x(1),145,43,40,C.purple)
      +arrow(x(ready),124,x(ready),201,C.blue,2.6)
      +block(x(ready),207,43,40,'+',C.teal,C.paper,24)
      +text(12,281,'주소 계산',18,C.purple,'start',650);
    if(ready>2) {
      svg+=block(x(2),207,43*(ready-2)-2,40,ready===3?'1':'대기 '+(ready-2),C.sand,C.orange,18);
    }
    svg+=text(622,281,'덧셈 대기 시간 '+(ready-2)+' 시간 '+(ready===3?'단위':'단위'),19,C.orange,'end',650);
    const note=ready===2?'Warp가 덧셈에 도달하자마자 load가 끝난다. 두 입력 모두 준비됐다.':
      'Warp는 시점 2에 덧셈에 도달한다. x가 도착하는 시점 '+ready+'까지 스케줄러는 실행 가능한 다른 warp의 명령어를 발행할 수 있다.';
    return {svg,note};
  }
});
