GPUFigures.add({
  id:'c12-smem',full:'ch13-fig06',
  title:'TMA offset이 가리키는 stage는 어디일까?',
  printCaption:'첫 16,512 byte 뒤에 A의 stage 여섯 개가 오고 이어서 B의 stage 여섯 개가 온다. Stage 0의 시작 위치는 A가 16,512 byte, B가 114,816 byte다.',
  controls:[{label:'Stage',min:0,max:5,initial:0}],height:225,
  render([k],{text,block,arrow,C}){
    let svg=text(22,23,'Prefix · 16,512 B',18,C.muted,'start')+text(618,23,'Each slot · 16,384 B',18,C.ink,'end');
    for(let i=0;i<2;i++){
      let y=51+82*i, base=16512+i*98304;
      svg+=text(24,y+21,i?'B':'A',20,C.ink,'start');
      for(let j=0;j<6;j++) svg+=block(56+j*94,y,90,40,j,j===k?(i?C.teal:C.blue):C.faint,j===k?C.paper:C.muted,20);
      svg+=text(56,y+60,base.toLocaleString('en-US')+' + '+k+' × 16,384 = '+(base+16384*k).toLocaleString('en-US')+' B',18,i?C.teal:C.blue,'start');
    }
    return {svg,note:'Stage '+k+'에서는 두 배열에서 같은 번호의 slot을 선택한다. 두 주소의 차이는 slot 여섯 개, 즉 98,304 byte다.'};
  }
});
