GPUFigures.add({
  id:'c02-tile-indices',
  title:"연속하지 않는 입력의 logical divide",
  printCaption:"첫 thread는 인덱스 0, 2, 4, 6을 고른다. A를 적용하면 각각 offset 0, 4, 1, 5가 된다.",
  controls:[{"label":"Thread","min":0,"max":5,"initial":0}],
  height:233,
  render([t],{text,block,arrow,C}){
    const base=8*Math.floor(t/2),j0=base+t%2;
    const x=i=>146+65*i;
    let svg=text(320,19,'Thread '+t+'     ·     시작 인덱스 '+j0,21,C.ink,'middle',650);
    svg+=text(16,64,'Index',19,C.blue,'start',600)+text(16,161,'Offset',19,C.teal,'start',600);
    const values=[];
    for(let k=0;k<2;k++)for(let j=0;j<8;j++){
      const o=2*(j%4)+Math.floor(j/4),picked=j%2===t%2;
      if(picked!==Boolean(k))continue;
      svg+=block(x(j)-29,44,58,40,base+j,picked?C.blue:C.faint,picked?C.paper:C.muted,20)
        +block(x(o)-29,141,58,40,base+o,picked?C.teal:C.faint,picked?C.paper:C.muted,20);
      svg+=arrow(x(j),88,x(o),137,picked?C.teal:C.rule,picked?2.8:1.4);
      if(picked)values.push(base+o);
    }
    svg+=text(320,212,'읽기 순서대로 나열한 offset     ·     '+values.join('   →   '),20,C.ink);
    return {svg,note:'A는 여덟 개씩 묶은 인덱스 중 앞의 네 개를 짝수 offset에, 뒤의 네 개를 홀수 offset에 대응시킨다.'};
  }
});
