GPUFigures.add({
  id:'c04-alias',
  title:'두 포인터가 가리키는 범위는 정말 겹치지 않을까?',
  printCaption:'원소가 여섯 개일 때 buf[1:]을 읽고 buf[:-1]에 쓰면 인덱스 1~4가 겹친다. 이름이 달라도 저장 공간은 같을 수 있다.',
  controls:[{label:'Views',options:['분리','제자리','이동'],initial:2}],height:221,
  render([k],{text,block,rect,C}){
    let svg=text(22,23,'물리 인덱스',17,C.muted,'start');
    for(let j=0;j<6;j++){
      let x=158+76*j,r=k===2?j>0:k===1||j>=3,w=k===2?j<5:k===1||j<3;
      svg+=text(x+34,23,j,18,C.muted)+block(x,47,69,42,r?'R':'',r?C.sky:C.faint,C.blue)
        +block(x,97,69,42,w?'W':'',w?C.sand:C.faint,C.orange)
        +(r&&w?rect(x-1,45,71,96,'none',C.red,3,2):'');
    }
    svg+=text(22,68,'읽기',18,C.blue,'start')+text(22,118,'쓰기',18,C.orange,'start')
      +block(22,166,585,41,['겹침 없음','6곳 겹침','4곳 겹침'][k],k?C.rose:C.mint,k?C.red:C.teal);
    return {svg,note:k?'테두리로 표시한 각 열에서 읽기와 쓰기가 모두 일어난다. Non-coherent load의 읽기 전용 조건을 위반한다.':'그림의 store는 입력 범위에 접근하지 않는다. 다른 모든 쓰기 작업도 읽기 전용 조건을 지켜야 한다.'};
  }
});
