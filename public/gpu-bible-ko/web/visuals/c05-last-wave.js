GPUFigures.add({
  id: 'c05-last-wave',
  title: '두 번째 wave에서 실제로 일하는 비율은 얼마일까?',
  printCaption: '149번째 CTA를 추가하면 1,000 cycle짜리 두 번째 wave가 생기고 그동안 SM 147개가 쉰다. Active throughput은 80% 그대로지만 elapsed throughput은 40.3%로 떨어진다.',
  controls:[{label:'CTA 수',min:111,max:296,initial:149}],
  height:272,
  render([n],{text,rect,line,C}){
    const waves=Math.ceil(n/148),slots=148*waves;
    let svg=text(16,21,n+'개 CTA · SM 148개',21,C.ink,'start',650)
      +text(624,21,'Wave마다 SM당 CTA 한 개',18,C.muted,'end');
    for(let w=0;w<2;w++){
      const x=14+w*310,active=Math.min(148,Math.max(0,n-148*w)),color=w?C.teal:C.blue;
      svg+=text(x+150,59,active?'Cycles '+w*1000+'–'+(w*1000+999):'두 번째 wave 없음',19,color,'middle',650);
      if(!active)continue;
      for(let i=0;i<148;i++)
        svg+=rect(x+3+8*(i%37),81+19*Math.floor(i/37),6,16,i<active?color:C.faint,i<active?'none':C.rule,1);
      svg+=text(x+150,180,active+'개 사용 중   ·   '+(148-active)+'개 유휴',19,color,'middle',600);
    }
    svg+=line(16,204,624,204)+text(320,238,'Elapsed throughput   80% × '+n+' / '+slots+' = '+(80*n/slots).toFixed(1)+'%',21,C.ink,'middle',650);
    return {svg,note:'한 칸은 SM 하나의 1,000 cycle을 나타낸다. '+(n===148?'CTA 하나만 추가해도 시간이 두 배로 늘어난다.':(slots-n)+' / '+slots+'개 slot이 쓰이지 않는다.')};
  }
});
