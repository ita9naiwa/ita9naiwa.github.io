GPUFigures.add({
  id:'c08-last-commit',
  title:'마지막에 빈 group을 commit하는 이유는?',
  printCaption:'마지막 wait에서 최신 group은 비어 있는 group 5다. 따라서 tile 3의 복사를 포함해 실제 복사 네 건이 모두 wait 대상이다.',
  controls:[],steps:['Prologue','k = 0','k = 1','k = 2','k = 3','Group 5 생략'],printStep:4,
  height:323,
  render(_, {rect,block,text,C},s){
    const skip=s===5, active=Math.min(s,4);
    let svg=text(10,19,'Group',18,C.muted,'start')+text(565,19,'Read',18,C.muted);
    for(let j=0;j<5;j++){
      const x=143+78*j;
      svg+=text(x,19,j+1,20,C.ink,'middle',650)+text(x,46,j===4?'Empty':'Tile '+j,17,C.muted);
    }
    for(let r=0;r<=4;r++){
      const last=r-(r===4&&skip?1:0), y=65+r*43;
      if(r===active)svg+=rect(3,y-3,634,42,C.paper,C.ink,5,1.7);
      svg+=text(95,y+18,r?'k = '+(r-1):'Prologue',18,C.ink,'end',600);
      for(let j=0;j<=last;j++){
        const covered=j<last, empty=j===4;
        svg+=block(108+78*j,y,70,36,covered?'Done':empty?'Empty':skip&&r===4?'Latest':'New',
          covered?C.mint:empty?C.lilac:C.sand,covered?C.teal:empty?C.purple:C.orange,17);
      }
      svg+=text(565,y+18,!r?'—':skip&&r===4?'Tile 3 위험':'Tile '+(r-1),18,skip&&r===4?C.red:C.ink,'middle',600);
    }
    svg+=text(320,302,skip?'Group 4가 아직 tile 3을 복사 중일 수 있다.':!s?'Prologue는 대기 없이 tile 0을 commit한다.':
      s===1?'wait_group(1) 이후에는 group 1이 완료된다.':'wait_group(1) 이후 group 1부터 '+s+'까지는 완료된다.',19,C.ink,'middle',600);
    return {svg,note:skip?'빈 group을 commit하지 않으면 group 4가 여전히 최신이다. 마지막 두 wait 중 어느 쪽도 이 group의 완료를 보장하지 않는다.':
      '행마다 group 하나가 추가된다. 최신 group만 wait 대상에서 제외한다. 이후 block이 동기화한 뒤 다른 thread의 데이터를 읽는다.'};
  }
});
