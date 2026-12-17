GPUFigures.add({
  id:'c03-reservations',
  title:'어느 warp가 첫 slot을 차지할까?',
  printCaption:'Warp A, B, C는 각각 slot을 5개, 7개, 2개 예약한다. 반환된 counter 값이 각 구간의 시작점이다. 순서를 바꾸면 구간은 옮겨져도 최종 합계는 14로 같다.',
  controls:[{label:'두 번째 순서',options:['ACB','BAC','BCA','CAB','CBA'],initial:3}],
  height:272,
  render([order],{text,block,line,arrow,C}){
    const ranges={A:[5,C.blue],B:[7,C.teal],C:[2,C.purple]};
    let svg='';
    ['ABC',['ACB','BAC','BCA','CAB','CBA'][order]].forEach((seq,r)=>{
      const y=28+134*r;
      svg+=text(26,y,seq.split('').join(' → '),21,C.ink,'start',650)
        +text(614,y,'최종 합계 14',18,C.muted,'end',550);
      let base=0;
      for(const warp of seq){
        const [count,ink]=ranges[warp];
        const left=26+base*42;
        svg+=text(left+count*21-1,y+34,warp,20,ink,'middle',700);
        for(let j=0;j<count;j++) svg+=block(left+42*j,y+51,40,34,base+j,ink,C.paper,19);
        svg+=arrow(left+20,y+26,left+20,y+49,ink,2.5);
        base+=count;
      }
    });
    svg+=line(24,133,616,133);
    return {svg,note:'화살표는 각 구간의 첫 slot을 가리킨다. 각 warp는 자신의 값을 더하기 전 counter를 받아 필요한 slot을 한 번에 예약한다.'};
  }
});
