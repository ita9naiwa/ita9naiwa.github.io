GPUFigures.add({
  id:'c17-tmem-reuse',
  title:'확률을 저장할 때 재사용할 수 있는 TMEM 열은?',
  printCaption:'4단계에서는 score와 확률이 모두 필요해 확률이 384~511열을 차지한다. 확률 사용을 한 단계 늦추면 동시에 사용하는 열이 128개 줄어든다.',
  controls:[{label:'P를 처음 쓰는 시점',options:['4단계','5단계'],initial:0}],
  height:342,
  render([delayed],{text,rect,line,C}){
    const x=t=>130+t*45;
    let svg=text(13,20,'Step',19,C.muted,'start',600);
    for(let t=0;t<=10;t++){
      svg+=text(x(t)+22,20,t,19,C.muted);
      svg+=line(x(t),38,x(t),260,C.rule,1,'3 4');
    }
    svg+=line(x(11),38,x(11),260,C.rule,1,'3 4');
    for(const [a,b,base,count,label,ink,tint] of [
      [0,10,0,256,'Output accumulator',C.blue,C.sky],
      [1,4,256,128,'Scores',C.teal,C.mint],
      [4+delayed,7,delayed?256:384,128,'Probabilities',C.orange,C.sand]
    ]){
      const y=40+base/128*55,width=x(b+1)-x(a)-4,height=55*count/128-5;
      svg+=rect(x(a)+2,y,width,height,tint,ink,4)
        +text(x(a)+2+width/2,y+height/2,label,19,ink,'middle',650);
    }
    for(const [y,label] of [[92,'0–255'],[176,'256–383'],[231,'384–511']]){
      svg+=text(113,y,label,18,C.ink,'end',600);
    }
    svg+=line(11,148,625,148,C.rule)+line(11,203,625,203,C.rule);
    svg+=text(12,285,'동시에 쓰는 최대 TMEM 열 수',20,C.ink,'start')
      +text(619,285,delayed?'384':'512',21,delayed?C.teal:C.orange,'end',700)
      +text(12,319,'올림 후 예약한 열 수',20,C.ink,'start')
      +text(619,319,512,21,C.ink,'end',700);
    return {svg,note:delayed?'5단계에는 score가 필요 없다. 확률은 256~383열을 쓸 수 있다. 할당량은 2의 거듭제곱으로 올리므로 여전히 512열을 예약한다.':'수명에 시작과 끝 단계가 모두 포함된다. 4단계에서 score와 확률은 서로 다른 열을 써야 한다.'};
  }
});
