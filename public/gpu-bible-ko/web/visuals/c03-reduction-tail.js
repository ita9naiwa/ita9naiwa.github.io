GPUFigures.add({
  id:'c03-reduction-tail',
  title:'어느 warp가 부분합을 제공할 수 있을까?',
  printCaption:'입력이 1,000개면 warp 7의 lane 여덟 개만 분기에 진입한다. 첫 shuffle에서 값을 줄 lane이 빠진다. 입력이 100만 개면 여섯 warp 전체가 분기를 건너뛰어서 여섯 칸이 기록되지 않는다.',
  controls:[{label:'범위를 벗어난 lane',options:['분기 건너뛰기','0을 더하기'],initial:0}],
  height:338,
  render([fixed],{text,rect,line,C}){
    let svg=text(15,18,'Warp',19,C.muted,'start',600);
    for(let w=0;w<8;w++) svg+=text(135+w*65,18,w,19,C.ink,'middle',600);
    [1000,1000000].forEach((n,r)=>{
      const last=Math.floor((n-1)/256),valid=n-last*256;
      const fmt=v=>v.toLocaleString('en-US');
      const y=56+140*r;
      svg+=text(15,y,fmt(n)+'개 입력',20,C.ink,'start',650)
        +text(621,y,'Block '+fmt(last)+'   ·   '+valid+'개 유효 thread',19,C.ink,'end',550)
        +text(15,y+45,'입력',18,C.muted,'start')
        +text(15,y+88,'Partial',18,C.muted,'start');
      for(let w=0;w<8;w++){
        const count=Math.min(32,Math.max(0,valid-32*w)),x=105+65*w;
        const missing=count<32&&!fixed;
        svg+=rect(x,y+26,60,38,fixed?C.mint:C.faint,C.rule,2);
        if(count) svg+=rect(x,y+26,60*count/32,38,C.blue,'none',2);
        svg+=text(x+30,y+45,count,19,count===32?C.paper:C.ink,'middle',650);
        const label=missing?(count?'?':'—'):count?'sum':'0';
        svg+=rect(x,y+72,60,32,missing?C.rose:count?C.sky:C.mint)
          +text(x+30,y+88,label,18,missing?C.red:count?C.blue:C.teal,'middle',650);
      }
    });
    svg+=line(15,173,621,173)
      +text(320,318,fixed?'녹색 lane은 0을 더하고 barrier에 참여한다.':'?   정의되지 않은 shuffle       —   쓰는 lane 없음',19,fixed?C.teal:C.red,'middle',600);
    return {svg,note:fixed?'256개 thread 모두 barrier에 도달한다. Warp 0은 warp_part의 모든 칸을 읽을 수 있다.':'막대의 파란 부분은 데이터가 있는 lane 수다. 이 lane들만 barrier에 도달하므로 두 block 모두 멈출 위험이 있다.'};
  }
});
