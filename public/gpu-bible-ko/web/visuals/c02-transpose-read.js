GPUFigures.add({
  id:'c02-transpose-read',
  title:'어느 bank가 각 lane에 데이터를 제공할까?',
  printCaption:'Lane 2는 두 layout에서 같은 원소를 읽는다. Padding을 넣으면 bank 0의 offset 64에서 bank 2의 offset 66으로 위치가 바뀐다.',
  controls:[{label:'Lane',min:0,max:31,initial:2}],
  height:326,
  render([t],{text,rect,C}){
    let svg=text(320,21,'Lane '+t+'의 읽기 위치 tile['+t+', 0]',23,C.ink,'middle',650);
    for(const [pitch,y,color] of [[32,52,C.blue],[33,190,C.teal]]){
      const addr=pitch*t,bank=addr%32;
      svg+=text(20,y+9,'Stride '+pitch,20,color,'start',700)
        +text(615,y+9,'Offset '+t+' × '+pitch+' = '+addr+'    →    Bank '+bank,19,C.ink,'end',600);
      for(let k=0;k<32;k++){
        const x=16+19*k;
        const used=pitch===33||k===0;
        const focus=k===bank;
        svg+=rect(x,y+33,17,30,focus?C.orange:used?color:C.faint,focus?C.orange:C.rule,2);
        if(focus||([0,8,16,24,31].includes(k)&&Math.abs(bank-k)>1))
          svg+=text(x+8.5,y+79,k,16,focus?C.orange:C.muted,'middle',focus?700:500);
      }
      svg+=text(320,y+111,pitch===32?'한 bank에 서로 다른 word 32개':'32개 bank에 word 하나씩',19,color,'middle',600);
    }
    return {svg,note:'상자 하나는 bank 하나다. 주황색은 lane '+t+'의 요청을 처리하는 bank다. 행마다 한 칸씩 추가하면 이 lane이 읽는 word는 '+t+'칸 이동한다.'};
  }
});
