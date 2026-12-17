GPUFigures.add({
  id:'c09-pair-loads',full:'ch08-fig03',
  title:'어느 피연산자를 두 번 읽을까?',
  printCaption:'같은 256 × 256 출력과 K 간격 64에서 B를 공유하면 두 CTA가 읽는 BF16 피연산자의 총량이 96 KiB에서 64 KiB로 줄어든다.',
  steps:['독립 CTA','B 공유','바이트 수 계산'], printStep:2, controls:[],height:222,
  render([],{text,block,rect,C},s){
    let svg=text(24,22,'CTA당 BF16 피연산자',19,C.ink,'start')+text(606,22,'KiB',18,C.muted,'end');
    for(let i=0;i<2;i++){
      let y=45+i*57;
      svg+=text(24,y+22,'CTA '+i,18,C.ink,'start')+block(96,y,145,44,'A'+i+' · 16',C.sky,C.blue)
        +block(245,y,145,44,'B'+(s?i:0)+' · 16',C.mint,C.teal)
        +(s?rect(394,y,145,44,C.paper,C.rule):block(394,y,145,44,'B1 · 16',C.mint,C.teal))
        +text(604,y+22,s?'32':'48',22,C.ink,'end',700);
    }
    svg+=block(24,164,582,46,['B0과 B1을 두 번씩 복사  ·  총 96 KiB','절반씩 한 번만 복사  ·  총 64 KiB','같은 연산량 ÷ ⅔의 바이트 수  =  FLOP/B 1.5배'][s],s?C.mint:C.faint);
    return {svg,note:['CTA마다 출력 행의 절반을 계산한다. 둘 다 B의 모든 열이 필요하다.','각 CTA가 B를 절반씩 가져와 공유한다. A는 여전히 각자 맡은 행을 가져온다.','CTA당 SMEM 기준 arithmetic intensity가 85.3에서 128 FLOP/B로 높아진다. 이 비율은 데이터 재사용 정도다. 실제 속도 향상은 시간을 재야 알 수 있다.'][s]};
  }
});
