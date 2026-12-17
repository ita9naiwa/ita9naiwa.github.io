GPUFigures.add({
  id:'c17-lifetime',
  title:'두 tile이 하나의 메모리 영역을 공유할 수 있을까?',
  printCaption:'이 예에서 A는 3단계까지 쓰이고 B는 4단계부터 쓰인다. 두 tile의 수명이 겹치지 않아 같은 16 KiB 영역을 쓸 수 있다.',
  controls:[{label:'B 시작 단계',min:1,max:5,initial:4}],height:251,
  render([start],{text,block,rect,C}){
    const overlap=start<=3;
    let svg=text(14,25,'Step',17,C.muted,'start');
    for(let i=0;i<8;i++){
      const x=79+68*i;
      svg+=text(x+32,25,i,17,C.muted)
        +block(x,48,64,45,i<=3?'A':'',i<=3?C.sky:C.faint,C.blue)
        +block(x,99,64,45,i>=start&&i<start+3?'B':'',i>=start&&i<start+3?C.mint:C.faint,C.teal);
      if(i>=start&&i<=3)svg+=rect(x,47,64,98,'none',C.red,4,2);
    }
    svg+=text(14,71,'16 KiB',16,C.blue,'start')+text(14,122,'16 KiB',16,C.teal,'start')
      +block(16,172,601,55,overlap?'Both live at step '+start+'  ·  need 32 KiB':'두 tile이 영역 하나를 공유 · 16 KiB',overlap?C.rose:C.mint,overlap?C.red:C.teal,20);
    return {svg,note:overlap?'B가 시작될 때 아직 A가 필요하다. 같은 위치에 B를 쓰면 사용 중인 값이 사라진다.':'B가 시작되기 전에 A가 끝난다. 마지막 사용이 완료됐고 배치 조건도 맞으면 재사용할 수 있다.'};
  }
});
