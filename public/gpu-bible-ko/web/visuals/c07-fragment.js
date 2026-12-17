GPUFigures.add({
  id:'c07-fragment',full:'ch04-fig05',
  title:'특정 출력 좌표는 어느 lane이 갱신할까?',
  printCaption:'m16n8k16의 C fragment에서 행 10은 lane group 2에 속하고 열 5는 그 안의 lane 2을 선택한다. 결과는 lane 10의 네 번째 register에 놓인다.',
  controls:[{label:'행',min:0,max:15,initial:10},{label:'열',min:0,max:7,initial:5}],
  height:312,
  render([r,c],{text,block,rect,grid,line,C}){
    const group=r%8,lane=group*4+(c>>1),v=2*(r>>3)+c%2;
    let svg=grid(25,11,8,16,25,18,(i,j,x,y)=>{
      const hit=i===r&&c===j, same=(i%8===group&&(j>>1)===(c>>1));
      return rect(x,y,23,16,hit?C.orange:same?C.blue:i%8===group?C.sky:C.faint,'none',1);
    });
    svg+=line(18,154,232,154,C.rule,2);
    svg+=text(267,37,'행 '+r+'   ·   열 '+c,20,C.orange,'start',700);
    svg+=text(267,82,'행 mod 8 = '+group,18,C.muted,'start');
    svg+=text(267,116,'열 쌍 = '+Math.floor(c/2),18,C.muted,'start');
    svg+=text(267,163,'Lane = 4 × '+group+' + '+(c>>1)+' = '+lane,22,C.blue,'start',700);
    svg+=grid(267,201,4,1,83,42,(_,i,x,y)=>block(x,y,76,42,'v'+i,i===v?C.orange:C.sky,i===v?C.paper:C.blue));
    svg+=text(267,274,'네 register를 가진 lane '+lane,17,C.muted,'start');
    return {svg,note:'이웃한 두 열의 배치가 여덟 행 아래에서 반복된다. 주황색 원소 v'+v+'의 소유자는 lane '+lane+'이다. 파란 칸 세 개도 같은 lane에 속한다.'};
  }
});
