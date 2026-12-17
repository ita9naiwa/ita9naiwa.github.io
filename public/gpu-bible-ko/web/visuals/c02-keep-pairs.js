GPUFigures.add({
  id: 'c02-keep-pairs',
  title: '어느 행이 남고 몇 쌍이 들어갈까?',
  printCaption: '원소를 세 칸 간격으로 고르면 열마다 행 0과 3이 남는다. 이렇게 얻은 네 쌍은 offset 0, 8, 16, 24에서 시작한다. 원소 수를 4로 정하면 앞의 두 쌍만 남는다.',
  controls: [{label: '원소 수', options: ['2','4','6','8'], initial: 1}],
  height: 334,
  render([choice], {grid,block,text,line,arrow,C}) {
    const pairs=choice+1;
    const label=(x,y,s,c=C.ink,size=20)=>text(x,y,s,size,c,'middle',650);
    const offsets=(start,y,w,h,active,fill,color)=>grid(start,y,4,2,w,h,(r,c,x,top)=>
      block(x,top,w-4,h-4,3*r+8*c,c<active?fill:C.faint,c<active?color:C.muted,20));
    let svg=label(120,20,'A의 offset')+label(474,20,'세 칸 간격',C.blue)
      +grid(12,51,4,6,55,39,(r,c,x,y)=>block(x,y,51,35,r+c*8,r%3?C.faint:C.sky,r%3?C.muted:C.blue,19))
      +offsets(337,50,70,43,4,C.sky,C.blue)
      +label(475,191,'선택 개수 '+2*pairs,C.teal)
      +offsets(337,212,70,43,pairs,C.mint,C.teal);
    for (const r of [0,1]) {
      const from=68.5+117*r,to=69.5+43*r;
      svg+=arrow(237,from,328,to,C.blue,2.3);
    }
    for(let p=0;p<pairs;p++) {
      const cx=370+70*p;
      svg+=line(cx,137,cx,161,C.teal,2.5)+arrow(cx,161,cx,169,C.teal,2.5);
    }
    svg+=label(120,311,'(6,4) : (1,8)',C.ink,19)
      +label(475,316,'(2,'+pairs+') : (3,8)',C.teal,19);
    const note=pairs===1?'한 쌍에 offset이 두 개이므로 첫 번째 열만으로 두 값을 모두 얻는다.':
      '각 열에서 offset을 두 개씩 가져온다. 앞의 '+(pairs*2)+'개 값이 채우는 열은 '+pairs+'개다. 행과 열의 stride는 여전히 3과 8이다.';
    return {svg,note};
  }
});
