GPUFigures.add({
  id:'c17-layout-inverse',
  title:'같은 셀에서 두 하드웨어 slot을 어떻게 알아낼까?',
  printCaption:'Thread 40은 첫 pass에서 원소 40을 갖는다. Vector store는 같은 셀이 warp 0의 thread 5에 있어야 한다. 목적지 layout은 그 slot을 다시 원소 40에 대응시킨다.',
  controls:[{label:'원소 번호',options:['0','9','40','129'],initial:2}],
  height:268,
  render([choice],{text,block,rect,arrow,C}){
    const e=[0,9,40,129][choice];
    const src=e%128,dst=Math.floor(e/8),a=Math.floor(e/128),b=e%8;
    const loc=t=>'Warp '+Math.floor(t/32)+'   lane '+(t%32);
    let svg=text(120,17,'Source slot',20,C.blue,'middle',700)
      +text(520,17,'Destination slot',20,C.teal,'middle',700);
    for(const [x,t,s,ink,tint] of [[18,src,a,C.blue,C.sky],[418,dst,b,C.teal,C.mint]]){
      svg+=rect(x,39,204,129,tint,ink,7)
        +text(x+102,65,loc(t),20,ink,'middle',600)
        +text(x+102,97,'Thread '+t,20,ink);
      for(let i=0;i<8;i++)svg+=block(x+7+i*24,122,21,31,i===s?i:'',i===s?ink:C.paper,C.paper,17);
    }
    svg+=block(260,72,120,60,'Cell '+e,C.sand,C.orange,22)
      +arrow(222,102,257,102,C.blue,3)+arrow(418,102,383,102,C.teal,3)
      +text(121,193,src+' + 128 × '+a+' = '+e,19,C.blue,'middle',600)
      +text(519,193,'8 × '+dst+' + '+b+' = '+e,19,C.teal,'middle',600)
      +arrow(110,231,528,231,C.ink,2.5)
      +text(320,251,'출발지에서 목적지로 변환',18,C.ink);
    const cost=src===dst?'같은 thread에 남는다':Math.floor(src/32)===Math.floor(dst/32)?'같은 warp 안에서 lane을 바꾼다':'다른 warp로 이동한다';
    return {svg,note:'각 thread의 slot 여덟 개에 0부터 번호를 매겼다. 원소 '+e+'에 목적지의 역함수를 적용한다. 이 원소는 '+cost+'.'};
  }
});
