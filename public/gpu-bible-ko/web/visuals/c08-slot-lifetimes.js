GPUFigures.add({
  id:'c08-slot-lifetimes',
  title:'겹치는 load 네 개에 slot 다섯 개가 필요한 이유는?',
  printCaption:'각 load를 최대한 늦게 시작해도 시각 8~10에는 tile 다섯 개가 slot을 차지한다. 첫 곱셈이 끝나면 바로 tile 5가 slot 0을 쓸 수 있다.',
  controls:[{label:'시각',min:0,max:20,initial:9}],
  height:355,
  render([t],{text,line,rect,block,dot,C}){
    const x=u=>108+25*u;
    let svg=text(16,21,'시각',18,C.muted,'start');
    for(let u=0;u<=20;u+=2){
      svg+=text(x(u),21,u,18,C.ink)+line(x(u),40,x(u),282,C.rule,1,'3 3');
    }
    let loads=0, muls=0;
    for(let i=0;i<6;i++){
      const issue=2*i, start=issue+8, end=start+2, y=44+i*40;
      const busy=t>=issue&&t<end;
      if(busy) {
        if(t<start) loads++;
        else muls++;
      }
      svg+=text(76,y+16,'Tile '+i,19,busy?C.ink:C.muted,'end',busy?700:500)
        +rect(x(issue),y,200,32,C.sky,'none',3)
        +rect(x(start),y,50,32,C.mint,'none',3);
      if(busy)svg+=dot(90,y+16,6,t<start?C.blue:C.teal);
    }
    svg+=line(x(t),38,x(t),283,C.orange,3)+dot(x(t),38,5,C.orange)+dot(x(t),283,5,C.orange);
    const count=loads+muls;
    svg+=block(26,303,169,39,loads+' load'+(loads===1?'':'s'),C.sky,C.blue,20)
      +text(214,322,'+',23,C.muted)
      +block(234,303,163,39,muls+' multipl'+(muls?'y':'ies'),C.mint,C.teal,20)
      +text(417,322,'=',23,C.muted)
      +block(437,303,179,39,count+' slot'+(count===1?'':'s')+' 사용 중',C.sand,C.orange,20);
    return {svg,note:'각 막대는 곱셈이 끊기지 않는 가장 늦은 발행 시각에 시작한다. 시각 '+t+', '+(count===5?'네 번의 load와 한 번의 곱셈이 겹친다.':count?'점으로 표시한 모든 tile에 아직 저장 공간이 필요하다.':'마지막 곱셈까지 끝났다.')};
  }
});
