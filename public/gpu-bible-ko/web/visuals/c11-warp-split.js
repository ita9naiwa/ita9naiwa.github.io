GPUFigures.add({
  id: 'c11-warp-split',
  title: 'Query 997의 출력을 어느 warp가 맡을까?',
  printCaption: 'Key를 기준으로 tile을 나누면 두 warp에 query 997의 부분 결과가 나뉘어 남는다. Query를 기준으로 나누면 warp 하나가 해당 행의 모든 key를 맡는다.',
  controls: [{label:'Query 행', min:994,max:1001,initial:997}],
  height: 339,
  render([q], {rect,text,line,arrow,C}) {
    const row=q-994;
    let svg=text(320,17,'CTA 하나에 query 8개 × key 8개',20,C.ink,'middle',600);
    for(const [panel,left,title] of [[0,65,'Key로 분할'],[1,389,'Query로 분할']]){
      const cx=left+112;
      svg+=text(cx,52,title,21,C.ink,'middle',700);
      for(let i=0;i<8;i++){
        const y=75+23*i;
        svg+=text(left-9,y+10,994+i,16,i===row?C.ink:C.muted,'end',i===row?700:500);
        for(let j=0;j<8;j++){
          const a=panel===0?j<4:i<4;
          svg+=rect(left+28*j,y,26,21,i===row?(a?C.blue:C.teal):(a?C.sky:C.mint),'none',2);
        }
      }
      if(panel===0) {
        svg+=line(cx-1,72,cx-1,259,C.ink,1.3,'3 3')
          +arrow(cx-56,264,cx-15,295,C.blue,2.5)+arrow(cx+56,264,cx+15,295,C.teal,2.5)
          +text(cx,315,'두 부분 결과 병합',20,C.ink,'middle',650);
      } else {
        const color=row<4?C.blue:C.teal;
        svg+=line(left-1,166,left+224,166,C.ink,1.3,'3 3')
          +arrow(cx,264,cx,295,color,2.5)
          +text(cx,315,'Warp '+(row<4?0:1)+'의 담당 행 '+q,19,color,'middle',650);
      }
    }
    return {svg,note:'파란색은 warp 0, 초록색은 warp 1이다. 진한 칸이 나타내는 score의 행 번호는 '+q+'이다. Query로 나누면 한 행이 그대로 유지된다.'};
  }
});
