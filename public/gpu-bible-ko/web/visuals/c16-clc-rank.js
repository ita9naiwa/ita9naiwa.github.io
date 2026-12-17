GPUFigures.add({
  id:'c16-clc-rank',
  title:'같은 cluster의 CTA는 CLC 응답에서 자기 tile을 어떻게 찾을까?',
  printCaption:'이 SM103 빌드에서는 R6의 최하위 bit가 1이다. Rank 2는 R5 하위 절반의 y 좌표에 1을 더해 tile (28, 11, 3)을 얻는다.',
  controls:[{label:'Cluster rank',options:['0','1','2','3'],initial:2},{label:'R6의 bit 0',options:['해제','설정'],initial:1}],
  height:319,
  render([rank,ok],{text,rect,block,line,grid,C}){
    const base=[0x1c,0x0003000a&0xffff,0x0003000a>>>16];
    let svg=text(16,19,'R6 bit 0 = '+ok,20,ok?C.teal:C.red,'start',700)
      +text(623,19,ok?'유효한 좌표':'좌표 조회 생략',20,ok?C.teal:C.red,'end',700);
    if(!ok){
      svg+=block(16,80,608,74,'이 cluster에 배정된 tile 없음',C.rose,C.red,21)
        +text(320,196,'새 요청 발행 중단',20,C.ink,'middle',650)
        +text(320,240,'진행 중인 요청은 끝까지 처리',20,C.ink);
      return {svg,note:'실패한 요청에는 쓸 수 있는 좌표가 없다. 앞서 발행한 요청이 작업을 반환할 수는 있다.'};
    }
    svg+=text(165,56,'R4',18,C.muted,'middle',600)
      +text(471,56,'R5',18,C.muted,'middle',600)
      +block(16,73,299,41,'0x0000001c',C.sky,C.blue,20)
      +block(322,73,148,41,'0003',C.lilac,C.purple,20)
      +block(472,73,152,41,'000a',C.mint,C.teal,20)
      +text(165,135,'x = 28',19,C.blue,'middle',700)
      +text(396,135,'z = 3',19,C.purple,'middle',700)
      +text(548,135,'y = 10',19,C.teal,'middle',700)
      +line(16,157,624,157,C.rule);
    svg+=grid(16,174,2,2,155,67,(r,c,x,y)=>{
      const i=r*2+c;
      return rect(x,y,149,61,i===rank?C.blue:C.faint)
        +text(x+74.5,y+16,'Rank '+i,17,i===rank?C.paper:C.muted,'middle',600)
        +text(x+74.5,y+42,'('+(base[0]+c)+', '+(base[1]+r)+', 3)',19,i===rank?C.paper:C.ink,'middle',650);
    });
    svg+=text(474,191,'First CTA   (28, 10, 3)',19,C.ink,'middle',600)
      +text(474,239,'Rank '+rank+' adds ('+rank%2+', '+(rank>>1)+', 0)',20,C.blue,'middle',700)
      +text(474,285,'Tile ('+(base[0]+rank%2)+', '+(base[1]+(rank>>1))+', 3)',21,C.ink,'middle',700);
    return {svg,note:'2 × 2 × 1 cluster에서는 x가 가장 빨리 변한다. Rank '+rank+'의 이동량은 x 방향으로 '+rank%2+', y 방향으로 '+(rank>>1)+'이다. 이 register layout은 여기서 분석한 역어셈블리의 사례다.'};
  }
});
