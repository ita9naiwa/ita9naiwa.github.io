GPUFigures.add({
  id:'c08-barrier',full:'ch07-fig02',
  title:'Producer가 도착해도 barrier가 열리지 않는 이유는?',
  steps:['초기화','예상량 등록','A 도착','B 도착'],
  controls:[],printStep:2,
  printCaption:'Producer가 도착하고 A가 8 KiB를 보냈다. B의 8 KiB가 아직 남아 phase 0이 끝나지 않았다. 두 counter가 모두 0에 도달해야 한다.',
  height:224,
  render(_, {rect,text,block,dot,arrow,C},s) {
    const bytes=[0,16,8,0][s];
    const pending=[1,0,0,1][s],phase=+(s===3);
    let svg=text(13,23,'남은 도착 수',18,C.muted,'start');
    svg+=block(188,6,135,40,pending+(s===3?' · 초기화됨':''),pending?C.sky:C.mint,pending?C.blue:C.teal);
    svg+=text(13,87,'남은 바이트',18,C.muted,'start');
    svg+=block(188,67,135,40,bytes+' KiB',bytes?C.sand:C.mint,bytes?C.orange:C.teal);
    svg+=arrow(337,55,399,55,C.muted);
    svg+=block(411,6,215,100,'Phase '+phase,phase?C.mint:C.faint,phase?C.teal:C.ink,26);
    ['A','B'].forEach((v,i)=>{
      const done=s>=i+2;
      svg+=block(14+157*i,149,150,55,v+'  ·  '+(done?'8 KiB 도착':'8 KiB'),done?C.teal:s?C.sand:C.faint,done?C.paper:s?C.orange:C.muted);
    });
    svg+=text(517,155,'Phase 0 대기',17,C.muted);
    svg+=text(517,189,phase?'준비됨':'대기 중',21,phase?C.teal:C.orange,'middle',700);
    return {svg,note:['Producer가 한 번 도착하기를 기다린다. 아직 등록한 transaction 바이트는 없다.',
      'Producer가 도착과 동시에 16 KiB를 등록한다. 남은 도착 수는 0이지만 두 전송 모두 끝나지 않았다.',
      'A 전송으로 8 KiB가 차감된다. Consumer는 아직 tile을 쓸 수 없다.',
      'B가 남은 바이트를 보낸다. 두 counter가 모두 0이 되면 phase가 바뀌고 다음 차례를 위해 도착 수가 초기화된다.'][s]};
  }
});
