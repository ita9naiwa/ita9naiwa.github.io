GPUFigures.add({
  id:'c08-double-buffer',
  title:'Producer가 기다려도 곱셈이 늦어지지 않을 수 있을까?',
  printCaption:'Producer는 시각 600부터 800까지 slot 0을 기다린다. Tile 1이 이미 slot 1에 있으므로 다음 곱셈은 제때 시작한다.',
  controls:[{label:'시각',min:0,max:1800,step:50,initial:700}],
  height:254,
  render([t],{text,line,rect,block,dot,C}){
    const x=u=>85+u*0.29;
    let svg=text(12,25,'시각',18,C.muted,'start');
    for(const u of [0,300,600,800,1100,1300,1800]){
      svg+=text(x(u),25,u,18,C.ink)+line(x(u),44,x(u),171,C.rule,1,'3 3');
    }
    for(const i of [0,1]){
      const y=54+59*i;
      svg+=text(12,y+23,'Slot '+i,19,C.ink,'start',600)+rect(x(0),y,522,46,C.faint);
    }
    for(const [i,start,mul] of [[0,0,300],[1,300,800],[2,800,1300]]){
      const y=54+59*(i%2);
      svg+=block(x(start)+1,y,85,46,'Load '+i,C.sky,C.blue,19)
        +block(x(mul)+1,y,143,46,'Multiply '+i,C.mint,C.teal,19);
      if(i) svg+=block(x(start+300)+1,y,56,46,'Held',C.sand,C.orange,17);
    }
    // Keep the cursor off the bar labels.
    for(const y of [49,108,167])svg+=dot(x(t),y,4,C.red);
    svg+=line(x(t),38,x(t),49,C.red,2)+line(x(t),167,x(t),185,C.red,2);
    const producer=t<300?'Tile 0 로드 중':t<600?'Tile 1 로드 중':t<800?'Slot 0 대기 중':t<1100?'Tile 2 로드 중':'Tile 3개 로드 완료';
    const consumer=t<300?'Tile 0 대기 중':t<1800?'곱셈 중인 tile '+Math.floor((t-300)/500):'Tile 3개 처리 완료';
    svg+=text(155,202,'Producer',18,C.muted)+text(155,231,producer,21,t>=600&&t<800?C.orange:C.blue,'middle',650)
      +text(485,202,'Consumer',18,C.muted)+text(485,231,consumer,21,C.teal,'middle',650);
    return {svg,note:'점은 처음 세 단계의 시각 '+t+'을 가리킨다. ‘Held’는 도착한 tile이 앞선 곱셈의 완료를 기다리는 상태다.'};
  }
});
