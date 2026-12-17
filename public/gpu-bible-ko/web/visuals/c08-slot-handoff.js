GPUFigures.add({
  id:'c08-slot-handoff',
  title:'지금 slot 0은 누가 사용할 수 있을까?',
  printCaption:'Full barrier가 consumer에게 tile 0 읽기를 허용한다. Producer가 여기에 tile 4를 덮어쓰려면 empty barrier로 반환 신호가 와야 한다.',
  controls:[],steps:['Tile 0 로드','행 1 읽기','반환','Tile 4 로드'],printStep:1,
  height:302,
  render(_, {text,block,arrow,rect,C},s){
    let svg=text(320,17,'Slot 네 개짜리 ring의 slot 0',21,C.ink,'middle',650);
    svg+=block(14,48,190,44,'Tile 0 로드',C.sky,C.blue,20)
      +block(436,48,190,44,'Tile 4 로드',C.sky,C.blue,20)
      +text(320,70,'Producer',20,C.blue,'middle',650);
    svg+=arrow(109,93,109,122,C.blue)+arrow(109,163,109,194,C.teal)
      +arrow(531,194,531,163,C.teal)+arrow(531,122,531,93,C.blue);
    svg+=block(36,123,146,39,'full[0]',s>=1?C.mint:C.faint,s>=1?C.teal:C.muted,20)
      +block(458,123,146,39,'empty[0]',s>=2?C.sky:C.faint,s>=2?C.blue:C.muted,20);
    svg+=text(320,172,'Consumer',20,C.teal,'middle',650)
      +block(14,195,190,44,'행 1 읽기',C.mint,C.teal,20)
      +arrow(211,217,427,217,C.teal)
      +text(320,202,'모든 행 완료',18,C.teal,'middle',600)
      +block(436,195,190,44,'반환',C.mint,C.teal,20);
    svg+=rect([11,11,433,433][s],[45,192,192,45][s],196,50,'none',C.orange,6,3);
    svg+=text(320,275,[
      'Consumer는 tile 0의 모든 바이트를 기다린다.',
      'Tile 0이 가득 찼어도 producer는 기다려야 한다.',
      '마지막 reader가 slot 0의 반환을 알린다.',
      'Producer가 slot 0에 다시 쓸 수 있다.'
    ][s],20,C.orange,'middle',650);
    return {svg,note:[
      'Producer가 full[0]에 바이트 수를 등록하고 TMA에 tile 0 복사를 요청한다.',
      'full[0]의 phase가 바뀌면 consumer가 읽을 수 있다. 지금 slot 0을 재사용하면 필요한 행을 덮어쓸 수 있다.',
      '지정된 각 consumer는 마지막 읽기 후 empty[0]에 신호를 보낸다. 마지막 도착으로 phase가 끝난다.',
      'empty[0]의 대기 조건이 충족된다. Producer가 full[0]에서 다음 차례를 시작한다.'
    ][s]};
  }
});
