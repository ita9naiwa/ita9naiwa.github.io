GPUFigures.add({
  id:'c12-stream',
  title:'읽는 쪽이 쓰는 쪽을 기다릴까?',
  printCaption:'활성 PyTorch stream에 CuTe kernel 실행을 등록하면 쓰기 다음에 읽기가 진행된다. 독립된 stream끼리 같은 순서를 보장하려면 의존성을 명시해야 한다.',
  controls:[{label:'Stream',options:['동일','독립','Event 대기'],initial:0}],height:217,
  render([mode],{text,block,arrow,line,C}){
    const x=mode===1?234:398, y=mode?113:46;
    let svg=text(22,69,'Torch',18,C.ink,'start')+text(22,136,'Other',18,C.muted,'start')
      +line(107,69,604,69)+line(107,136,604,136)
      +block(112,46,226,46,'Write X',C.sky,C.blue,20)
      +block(x,y,198,46,'Read X',mode===1?C.rose:C.mint,mode===1?C.red:C.teal,20)
      +arrow(109,187,600,187,C.muted)+text(105,187,'Time',16,C.muted,'end');
    if(mode!==1)svg+=arrow(341,69,393,y+23,C.teal,3);
    else svg+=line(234,96,338,96,C.red,3);
    return {svg,note:['같은 stream에서는 host가 두 작업을 연달아 등록해도 순서대로 실행된다.','여기서는 쓰기가 끝나기 전에 읽기가 시작될 수 있다. 같은 pointer를 쓴다고 순서까지 보장되지는 않는다.','쓰기가 끝나면 event를 기록한다. 다른 stream은 X를 읽기 전에 이 event를 기다리게 한다.'][mode]};
  }
});
