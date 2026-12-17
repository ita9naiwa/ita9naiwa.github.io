GPUFigures.add({
  id: 'c07-wait-tail',
  title: '곱셈 시점에 아직 처리 중일 수 있는 group은?',
  printCaption: '반복 5에서는 테두리를 두른 tile이 준비된 상태다. 반복 6과 7에서는 아직 처리 중일 수 있는 group에 테두리가 놓인다.',
  controls: [{label:'Wait 개수', options:['항상 2','끝에서 줄이기'],initial:0}],
  height: 417,
  render([fixed], {text,rect,line,C}) {
    let svg = text(213,18,'Commit한 group',20,C.ink,'middle',650);
    for (const [x,label] of [[31,'k'],[407,'후속 수'],[478,'Wait N'],[573,'Tile k']]) {
      svg+=text(x,52,label,18,C.ink,'middle',600);
    }
    for(let g=0;g<8;g++) svg+=text(80+38*g,52,g,18,C.muted);
    for(let k=0;k<8;k++) {
      const y=86+34*k, last=Math.min(k+2,7), newer=last-k;
      const n=fixed?newer:2, ready=last-n, safe=ready>=k;
      const col=safe?C.teal:C.red;
      svg+=text(31,y,k,18,C.ink,'middle',650);
      for(let g=0;g<=last;g++) {
        const color=g<=ready ? C.teal : C.sand;
        svg+=rect(65+38*g,y-12,30,24,color,g<=ready?'none':C.orange,3);
      }
      svg+=rect(62+38*k,y-15,36,30,'none',safe?C.ink:C.red,4,3)
        +text(407,y,newer,19,C.ink)
        +text(478,y,n,19,C.ink)
        +text(573,y,safe?'준비됨':'위험',18,col,'middle',650);
    }
    svg+=line(10,273,630,273,C.rule,1.5)
      +rect(57,363,25,19,C.teal)
      +text(93,372,'완료 보장',18,C.ink,'start')
      +rect(328,363,25,19,C.sand,C.orange)
      +text(364,372,'진행 중일 수 있음',18,C.ink,'start')
      +text(320,402,fixed?'마지막 두 wait는 각각 미완료 group 1개와 0개를 허용한다.':'반복 6과 7은 마지막 두 group 중 하나가 필요하다.',19,fixed?C.teal:C.red,'middle',600);
    return {svg,note:'Group마다 tile 하나가 있다. ‘후속 수’는 읽을 tile 뒤에 commit한 group의 수다. N이 이 수 이하여야 wait가 해당 tile의 완료를 보장한다.'};
  }
});
