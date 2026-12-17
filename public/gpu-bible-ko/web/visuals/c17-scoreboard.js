GPUFigures.add({
  id:'c17-scoreboard',full:'ch17-fig04',
  title:'Consumer가 기다리는 scoreboard bit는?',
  printCaption:'Scoreboard 2를 지정한 producer는 consumer의 wait mask에서 bit 2에 대응한다. 이 의존성만 있으면 6 bit mask는 000100이다.',
  controls:[{label:'Scoreboard',min:0,max:5,initial:2}],steps:['생성','대기','해제'],printStep:1,height:240,
  render([k],{text,block,C},s){
    let svg=text(19,27,'Slot',18,C.muted,'start')+text(19,82,'Pending',18,C.muted,'start')+text(19,142,'Wait mask',18,C.muted,'start');
    for(let i=0;i<6;i++){
      const x=126+82*i,bit=5-i,hit=bit===k;
      svg+=text(x+38,27,bit,19,C.ink)
        +block(x,56,76,48,hit&&s!==2?'Busy':'Free',hit&&s!==2?C.sand:C.faint,hit&&s!==2?C.orange:C.muted)
        +block(x,118,76,48,s?Number(hit):'–',hit&&s?C.sky:C.faint,hit&&s?C.blue:C.muted,22);
    }
    svg+=block(19,186,594,43,['Producer sets slot '+k,'Wait mask = '+(1<<k).toString(2).padStart(6,'0')+'  ·  consumer blocked','Slot '+k+' is clear  ·  dependency satisfied'][s],s===2?C.mint:C.faint);
    return {svg,note:['Producer는 scoreboard를 번호로 지정한다. 해당 열을 따라 아래쪽 wait mask까지 내려가 보자.','Consumer는 여러 의존성을 bit로 지정한다. Slot 0은 오른쪽에 있다.','Producer가 끝나면 대기 상태가 달라진다. 명령어에 인코딩된 mask는 바뀌지 않는다.'][s]};
  }
});
