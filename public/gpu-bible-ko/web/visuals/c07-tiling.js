GPUFigures.add({
  id:'c07-tiling',full:'ch04-fig04',
  title:'CTA tile에서 lane 하나까지',
  steps:['CTA','Warp','Lane'],
  controls:[{label:'Warp',options:['0','1','2','3'],initial:0}],
  printStep:2,
  printCaption:'128 × 128 출력 tile 하나에 64 × 64 warp tile 네 개가 들어간다. Warp의 lane 32개는 각각 출력 8 × 4개를 담은 subtile 네 개를 갱신한다.',
  height:266,
  render([w],{block,text,grid,rect,arrow,C},step){
    let svg=text(117,18,'128 × 128',19,C.ink,'middle',700);
    svg+=grid(13,44,2,2,106,106,(r,c,x,y)=>{
      const i=r*2+c;
      return block(x,y,101,101,'Warp '+i,i===w?C.blue:C.sky,i===w?C.paper:C.blue,18);
    });
    if(!step) {
      svg+=text(422,103,'Warp 4개 × 출력 4,096개',21,C.blue,'middle',600);
      svg+=text(422,150,'CTA당 출력 16,384개',20,C.ink);
    } else {
      svg+=arrow(230,147,275,147,C.blue,3);
      svg+=text(448,18,'Warp '+w+'   ·   64 × 64',19,C.blue,'middle',600);
      svg+=grid(291,44,16,8,20,26,(r,c,x,y)=>{
        const on=step===2&&r===0&&c%4===0;
        return rect(x,y,18,24,on?C.orange:step===1&&c<4?C.teal:Math.floor(c/4)%2?C.sky:C.faint,'none',2);
      });
    }
    return {svg,note:['한 CTA가 크기가 같은 네 사분면을 덮는다. 각 warp가 출력 tile의 한 사분면 전체를 맡는다.',
      '작은 칸 하나는 출력 8행 4열이다. 처음 32칸이 warp의 한 번 반복에 해당한다.',
      '주황색은 lane 하나다. 이 lane은 네 번 반복해 출력 4 × 8 × 4 = 128개를 담당한다. Lane 32개가 warp tile 전체를 덮는다.'][step]};
  }
});
