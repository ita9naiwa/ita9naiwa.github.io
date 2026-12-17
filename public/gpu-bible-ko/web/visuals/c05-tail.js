GPUFigures.add({
  id: 'c05-tail',
  title: '처음으로 범위를 벗어나는 접근은 어디서 생길까?',
  printCaption: 'Block 3의 마지막 warp는 thread 224에서 시작한다. 원소가 1,000개면 첫 lane 여덟 개는 유효하고 나머지 24개는 범위 검사가 필요하다.',
  controls:[{label:'원소 수',min:993,max:1024,initial:1000}],
  height:224,
  render([n],{text,rect,line,C}){
    const valid=n-992;
    let svg=text(16,21,'Block 3  ·  Warp 7',21,C.ink,'start',650)
      +text(624,21,valid+'개 유효   ·   '+(32-valid)+'개 범위 초과',20,C.red,'end',600);
    for(let i=0;i<32;i++){
      const x=16+19*i;
      svg+=rect(x,68,17,47,i<valid?C.teal:C.rose,i<valid?C.teal:C.red,2);
      if([0,8,16,24,31].includes(i))svg+=text(x+8.5,51,i,17,C.muted);
    }
    const split=15+19*valid;
    svg+=line(split,63,split,124,C.ink,2)
      +text(16,142,'Lane 0은 992 읽기',18,C.teal,'start',600)
      +text(624,142,'Lane 31은 1,023 읽기',18,valid===32?C.teal:C.red,'end',600)
      +text(320,189,valid===32?'모든 인덱스가 할당 범위 안에 있음':'첫 범위 초과 인덱스   3 × 256 + '+(224+valid)+' = '+n.toLocaleString('en-US'),21,C.ink,'middle',650);
    return {svg,note:valid===32?'네 block이 모두 찼다.':'Thread '+(224+valid)+'의 위치는 block 3의 마지막 warp에서 lane '+valid+'. 첫 읽기부터 배열 범위를 벗어난다.'};
  }
});
