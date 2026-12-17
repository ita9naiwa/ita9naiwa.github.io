GPUFigures.add({
  id: 'c05-particle',
  title: '각 x 좌표는 어느 sector에서 읽을까?',
  printCaption: 'Thread 여덟 개가 입력 sector 세 개에서 x 좌표를 읽고 출력 sector 하나에 쓴다. Thread 2는 slot 6의 값을 slot 2에 복사한다.',
  controls:[{label:'Thread',min:0,max:7,initial:2}],
  height:247,
  render([t],{text,rect,line,arrow,C}){
    let svg=text(16,21,'입자 레코드',20,C.ink,'start',650)
      +text(624,21,'Thread '+t+'의 읽기 위치 · slot '+3*t,20,C.orange,'end',650);
    for(let s=0;s<3;s++){
      const x=14+204*s;
      svg+=rect(x,49,200,63,C.faint,C.rule)
        +text(x+100,65,'Sector '+s,18,C.muted);
      for(let k=0;k<8;k++){
        const j=8*s+k,active=j===3*t;
        svg+=rect(x+4+24*k,81,23,27,active?C.orange:j%3?C.paper:C.sky)
          +text(x+15.5+24*k,94,'xyz'[j%3]+Math.floor(j/3),16,active?C.paper:j%3?C.muted:C.blue,'middle',600);
      }
    }
    const src=29.5+204*Math.floor(3*t/8)+24*(3*t%8);
    svg+=rect(14,166,608,39,C.mint,C.teal)
      +arrow(src,113,52+76*t,165,C.orange,2.5);
    for(let j=0;j<8;j++)
      svg+=rect(17+76*j,169,70,33,j===t?C.orange:C.mint)
        +text(52+76*j,185,'x'+j,20,j===t?C.paper:C.teal,'middle',650);
    svg+=text(16,227,'출력 sector 0',20,C.teal,'start',650)
      +text(624,227,'쓰기 위치 · slot '+t,20,C.orange,'end',650);
    return {svg,note:'입력 한 칸에 float 하나가 들어간다. 바이트 '+12*t+'의 위치는 sector '+Math.floor(12*t/32)+'. 출력 위치는 바이트 '+4*t+' (sector 0).'};
  }
});
