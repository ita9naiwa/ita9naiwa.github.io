GPUFigures.add({
  id:'c12-query-rounds',
  title:'K6에서 한 차례에 query tile을 몇 개 처리할까?',
  printCaption:'한 구간은 SM 네 개를 나타내며 SM마다 CTA 하나가 상주한다. Token이 4,096개이면 CTA 148개가 각각 query tile 세 개를 처리한다. 그중 68개만 네 번째 tile까지 처리한다.',
  controls:[{label:'Token 수',min:1024,max:4096,step:256,initial:4096}],
  height:316,
  render([s],{text,rect,line,C}){
    const tiles=s/256*8*4, ctas=Math.min(tiles,148);
    let svg=text(18,23,'4 batches × 8 heads × '+s/256+' tiles',20,C.ink,'start',650)
      +text(622,23,tiles+' tiles on '+ctas+' CTAs',20,C.blue,'end',700);
    const left=119, width=444;
    svg+=text(left,61,'SM 0',17,C.muted,'start')
      +text(left+width,61,'SM 147',17,C.muted,'end')
      +text(619,61,'Tiles',17,C.muted,'end');
    for(let round=0;round<4;round++){
      const y=83+44*round;
      const count=Math.min(148,Math.max(0,tiles-148*round));
      const color=count===148?C.blue:count?C.teal:C.muted;
      svg+=text(14,y+15,'Round '+(round+1),19,color,'start',600)
        +rect(left,y,width,30,C.faint,C.rule,2)
        +text(619,y+15,count,19,color,'end',700);
      if(count)svg+=rect(left,y,count*3,30,color,'none',2);
      for(let j=4;j<148;j+=4)svg+=line(left+j*3,y,left+j*3,y+30,C.paper,1);
    }
    svg+=line(14,259,626,259,C.rule)
      +text(320,287,tiles+' ÷ 148 = '+(tiles/148).toFixed(2)+'회 (전체 SM 평균)',20,C.ink,'middle',650);
    return {svg,note:'모든 작업 시간이 같다고 가정한 모델에서 한 구간은 SM 네 개다. '+(tiles<148?(148-tiles)+'개의 SM에는 tile이 배정되지 않는다.':'마지막 tile '+tiles%148+'개는 이미 grid에 있는 CTA를 재사용한다.')+' 이 수치는 작업 수다. 시간을 실측한 값은 아니다.'};
  }
});
