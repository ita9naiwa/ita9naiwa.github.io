GPUFigures.add({
  id:'c16-grid-wait',
  title:'마지막 CTA가 grid barrier에 도달할 수 있을까?',
  printCaption:'SM 148개에 상주 slot이 하나씩 있다. 148번째 CTA가 도착하면 마지막 slot까지 찬다. 다른 CTA들이 149번째 CTA를 기다리는 동안 정작 그 CTA는 시작할 수 없다.',
  controls:[{label:'참여 CTA 수',options:['148','149','296'],initial:1}],
  height:306,
  render([choice],{grid,rect,line,text,block,C}){
    const n=[148,149,296][choice], stuck=n>148;
    let svg=text(16,18,'148 resident slots',20,C.ink,'start',700)
      +text(620,18,'Target    '+n+' arrivals',20,C.ink,'end',700);
    for(let step=0;step<2;step++){
      const y=46+99*step, count=147+step, done=count===n;
      const color=done?C.teal:step?C.red:C.blue;
      svg+=text(16,y+12,count+' arrivals',19,color,'start',700)
        +text(287,y+12,(148-count)+' free '+(step?'slots':'slot'),19,C.muted)
        +text(621,y+12,(n-count)+' yet to start',19,C.muted,'end');
      svg+=grid(16,y+33,37,4,16.5,13,(r,c,x,top)=>{
        const used=r*37+c<count;
        return rect(x,top,13,10,used?color:C.paper,used?'none':C.orange,1,2);
      });
    }
    svg+=block(16,248,608,46,stuck?'148개 모두 대기 중이라 slot이 비지 않는다.':'148개가 모두 도착해 barrier를 해제할 수 있다.',stuck?C.rose:C.mint,stuck?C.red:C.teal,20);
    return {svg,note:'사각형 하나는 SM slot 하나다. '+(stuck?'대기열의 CTA '+(n-148)+'개가'+(n-148===1?' 필요로 하는':' 필요로 하는')+' slot은 이미 대기 중인 block이 차지하고 있다.':'이 grid는 모두 들어간다. 그래도 block들이 함께 실행될 수 있도록 보장하려면 cooperative launch가 필요하다.')};
  }
});
