GPUFigures.add({
  id: 'c11-causal-tail',
  title: '마지막 CTA는 왜 여전히 tile 128개를 방문할까?',
  printCaption: 'Query CTA 128개가 한 wave에 실행될 때 미래 tile을 건너뛰면 전체 방문 횟수는 16,384회에서 8,256회로 줄어든다. 마지막 CTA는 여전히 key tile 128개를 모두 처리한다.',
  controls: [
    {label:'Query CTA',min:0,max:127,initial:15},
    {label:'스케줄',options:['미래 tile 건너뛰기','모든 tile 방문'],initial:0}
  ],
  height: 325,
  render([cta,all],{rect,text,line,dot,C}){
    const count=all?128:cta+1, dx=3.5, x=83+dx*(cta+0.5);
    let svg=text(320,19,'CTA별 key tile 방문 수   ·   CTA당 query 64개',20,C.ink,'middle',650);
    const base=233;
    for(const n of [0,32,64,96,128]){
      const y=base-n*1.4;
      svg+=line(80,y,533,y,C.rule)+text(65,y,n,18,C.muted,'end');
    }
    for(let i=0;i<128;i++){
      const h=(all?128:i+1)*1.4;
      svg+=rect(83+dx*i,base-h,dx,h,i===cta?C.orange:i===127?C.blue:C.mint,'none',0);
    }
    for(const n of [0,32,64,96,127])
      svg+=text(83+(n+0.5)*dx,252,n,17,C.muted);
    svg+=dot(x,base-count*1.4,5,C.orange)
      +text(584,55,'128',19,C.blue,'middle',650)
      +text(584,80,'tiles',18,C.blue)
      +line(535,55,559,55,C.blue,2)
      +text(320,284,'CTA '+cta+'   ·   queries '+(cta*64)+'–'+(cta*64+63)+'   ·   '+count+(count===1?'회 방문':'회 방문'),20,C.orange,'middle',650)
      +text(320,311,(all?'16,384':'8,256')+'회 방문   ·   가장 오래 걸리는 CTA는 여전히 128회',19,C.ink,'middle',600);
    return {svg,note:'길이가 8,192인 head 하나의 tile 방문 횟수다. 실제 시간은 masking 비용, 실행 순서, 유휴 SM이 맡을 수 있는 작업량에도 좌우된다.'};
  }
});
