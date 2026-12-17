GPUFigures.add({
  id:'c12-layout-offsets',
  title:'2 × 4 tile의 stride를 바꾸면 무엇이 달라질까?',
  printCaption:'두 layout에서 logical index 5는 모두 1행 2열을 가리킨다. 열 stride를 2에서 1로 바꾸면 이 셀의 offset은 5에서 6으로 바뀐다.',
  controls:[{label:'Logical index',min:0,max:7,initial:5}],
  height:234,
  render([i],{grid,text,rect,C}){
    const r=i%2,c=Math.floor(i/2);
    let svg=text(320,22,'Index '+i+'    →    row '+r+', column '+c,22,C.ink,'middle',700);
    for(const [j,title,color,fill] of [[0,'Colex index',C.blue,C.sky],[1,'Strides (1, 2)',C.teal,C.mint],[2,'Strides (4, 1)',C.purple,C.lilac]]){
      const left=38+210*j;
      svg+=text(left+81,62,title,19,color,'middle',700);
      for(let k=0;k<4;k++)svg+=text(left+19+41*k,94,k,17,C.muted);
      for(let k=0;k<2;k++)svg+=text(left-16,129+40*k,k,17,C.muted);
      svg+=grid(left,111,4,2,41,40,(a,b,x,y)=>{
        const v=j===2?4*a+b:a+2*b, selected=a===r&&b===c;
        return rect(x,y,38,36,selected?color:fill,'none',4)
          +text(x+19,y+18,v,20,selected?C.paper:color,'middle',650);
      });
      svg+=text(left+81,212,j?'Offset '+(j===1?i:4*r+c):'Index '+i,19,color,'middle',650);
    }
    return {svg,note:'세 격자에서 행과 열 번호는 같다. 첫 layout은 각 열을, 두 번째 layout은 각 행을 연속으로 저장한다.'};
  }
});
