GPUFigures.add({
  id: 'c15-join',
  title: 'Main stream은 언제 기다려야 할까?',
  printCaption: 'Fork event는 x가 준비되는 즉시 shared MLP를 시작하게 한다. 덧셈 직전에 join을 기다리면 routing과 expert 곱셈을 shared MLP와 겹쳐 실행할 수 있다.',
  controls:[{label:'Join 대기 시점',options:['Routing 전','덧셈 전'],initial:1}],
  height:241,
  render([late],{text,block,arrow,line,dot,C}){
    const routed=late?177:333,join=late?509:325,end=late?421:308;
    let svg=text(18,21,'CUDA Graph',20,C.ink,'start',650)
      +text(622,21,'Stream 실행 순서 개요',18,C.muted,'end')
      +text(16,87,'Main',19,C.ink,'start',600)
      +text(16,169,'Aux',19,C.ink,'start',600)
      +block(82,66,78,42,'x ready',C.faint,C.ink,18)
      +line(160,87,616,87,C.rule,2)
      +block(routed,66,late?317:181,42,'Route + multiply',C.sky,C.blue,19)
      +block(178,148,end-178,42,'Shared MLP',C.mint,C.teal,18)
      +block(530,66,86,42,'Add',C.lilac,C.purple,19)
      +text(165,49,'Fork',18,C.blue,'middle',600)
      +dot(165,87,4,C.blue)+arrow(165,92,178,148,C.blue,2)
      +text(join,213,'Join',18,C.teal,'middle',600)
      +line(end,169,join,169,C.teal,2)+dot(join,169,4,C.teal)
      +arrow(join,165,join,92,C.teal,2);
    if(!late)svg+=block(178,66,130,42,'Wait',C.sand,C.orange,19);
    return {svg,note:late?'마지막 덧셈에 두 출력이 필요해지기 전까지 routing한 작업은 독립적으로 실행할 수 있다.':'즉시 기다리면 입력만 공유하는데도 shared MLP가 끝나야 routing이 시작된다.'};
  }
});
