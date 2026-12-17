GPUFigures.add({
  id: 'c05-host-clock',
  title: '타이머는 언제 멈출까?',
  printCaption: 'Python 호출은 0.1 ms에 반환된다. GPU의 결과까지 기다리면 dispatch를 포함한 측정 시간은 8 ms다.',
  controls:[{label:'측정 종료',options:['반환 시','동기화 후'],initial:0}],
  height:219,
  render([sync],{text,block,rect,line,dot,C}){
    const end=sync?604:267;
    let svg=text(18,21,'Host timer',21,C.ink,'start',650)+text(621,21,'경과 시간 '+(sync?'8':'0.1')+' ms',21,C.blue,'end',650)
      +rect(118,51,end-118,102,C.sky)
      +text(18,78,'Python',19,C.ink,'start',600)
      +block(118,60,149,36,'작업 등록',C.blue,C.paper,19)
      +block(271,60,333,36,sync?'완료 대기':'다른 코드 실행 가능',sync?C.sand:C.faint,sync?C.orange:C.muted,19)
      +text(18,128,'Stream',19,C.ink,'start',600)
      +block(211,110,393,36,'GPU 작업',C.teal,C.paper,19);
    for(const [x,label] of [[118,'0'],[267,'0.1 ms'],[604,'8 ms']])
      svg+=line(x,49,x,157,x===end?C.blue:C.muted,x===end?2:1,'4 3')
        +text(x,173,label,18,x===end?C.blue:C.ink,'middle',600);
    svg+=dot(end,49,5,C.blue)+text(320,204,'호출 시작 후 경과 시간  ·  실제 시간 비율과 다름',17,C.muted);
    return {svg,note:sync?'측정 종료 시점은 GPU 작업의 완료에 달렸다. 장치 전체를 동기화하면 다른 stream의 작업도 기다릴 수 있다.':'Host 타이머가 멈춘 뒤에도 결과가 나올 때까지 7.9 ms를 더 기다려야 한다.'};
  }
});
