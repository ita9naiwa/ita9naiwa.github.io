GPUFigures.add({
  id:'c02-thread-values',
  title:'두 thread가 여덟 값을 나눠 가지면 무엇이 달라질까?',
  printCaption:'같은 여덟 칸을 짝수와 홀수 주소로 나누거나 연속한 두 구간으로 나눌 수 있다. 두 layout 모두 thread당 값이 네 개다.',
  controls:[{label:'Thread',options:['0','1'],initial:0}],
  height:220,
  render([t],{block,text,grid,C}) {
    let svg=text(14,18,'Offset',17,C.muted,'start');
    for(let i=0;i<8;i++)svg+=text(154+61*i,18,i,18,C.muted);
    ['t + 2v','4t + v'].forEach((label,k)=>{
      const y=44+k*69;
      svg+=text(14,y+27,label,20,C.ink,'start',600,true);
      svg+=grid(126,y,8,1,61,50,(_,j,x)=>{
        const owner=k?Math.floor(j/4):j%2, v=k?j%4:Math.floor(j/2);
        return block(x,y,56,53,owner===t?'v'+v:'–',owner===t?(k?C.teal:C.blue):C.faint,owner===t?C.paper:C.muted);
      });
    });
    svg+=text(320,196,'Thread '+t+'   ·   내부 값 네 개, v0~v3',18,C.ink);
    return {svg,note:'첫 layout에서 thread '+t+'은 한 칸씩 건너뛰어 값을 읽는다. 두 번째에서는 네 값이 연속하므로 FP32라면 정렬된 vector load 한 번으로 읽을 수 있다.'};
  }
});
