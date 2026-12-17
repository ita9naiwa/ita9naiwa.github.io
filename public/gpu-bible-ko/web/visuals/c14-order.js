GPUFigures.add({
  id:'c14-order',
  title:'한 rank가 collective를 건너뛰면 어떻게 될까?',
  printCaption:'같은 communicator에서 두 rank는 서로 대응하는 collective를 같은 순서로 발행해야 한다. 한쪽이 all-reduce를 건너뛰면 다음 연산부터 상대와 맞지 않는다.',
  controls:[{label:'Rank 1',options:['모두 호출','두 번째 생략'],initial:1}],height:218,
  render([skip],{text,block,line,C}){
    let svg='';
    const ops=['Broadcast','All-reduce','All-gather'];
    for(let i=0;i<3;i++){
      let x=97+176*i,ok=!skip||i===0;
      svg+=text(x+84,22,'Call '+(i+1),17,C.muted)
        +block(x,46,165,46,ops[i],C.sky,C.blue)
        +line(x+82,95,x+82,124,ok?C.teal:C.red,3,ok?'':'5 3')
        +block(x,128,165,46,ops[i+(ok?0:1)]||'–',ok?C.mint:C.rose,ok?C.teal:C.red);
    }
    svg+=text(17,68,'Rank 0',17,C.muted,'start')+text(17,150,'Rank 1',17,C.muted,'start')
      +text(320,199,skip?'호출 2에서 처음 불일치':'세 쌍 모두 일치',18,skip?C.red:C.teal);
    return {svg,note:skip?'Rank 1에서 나머지 호출이 왼쪽으로 밀린다. 두 쪽 모두 멈추거나 오류를 낼 수 있다.':'각 열은 두 rank의 collective 순서에서 같은 차례를 나타낸다.'};
  }
});
