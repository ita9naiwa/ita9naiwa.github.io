GPUFigures.add({
  id:'c02-compose',
  title:'원소를 세 칸 간격으로 고르면 어느 위치에 놓일까?',
  printCaption:'두 격자에 같은 네 칸을 표시했다. 열마다 padding을 두 칸 넣으면 논리 인덱스 0, 3, 6, 9가 차례로 메모리의 0, 3, 8, 11번 칸에 놓인다.',
  controls:[
    {label:'입력 i',options:['0','1','2','3'],initial:2},
    {label:'열당 padding',options:['0','2'],initial:1}
  ],
  height:362,
  render([i,p],{grid,rect,text,arrow,C}){
    const pitch=6+2*p, j=3*i, r=j%6, c=Math.floor(j/6), offset=r+pitch*c;
    const label=(x,y,t,color)=>text(x,y,t,21,color,'middle',650);
    let svg=label(149,22,'논리 인덱스 j',C.blue)+label(491,22,'Offset A(j)',C.teal);
    for(const [x,stride,ink,tint] of [[15,6,C.blue,C.sky],[357,pitch,C.teal,C.mint]]){
      svg+=grid(x,47,4,6,68,39,(row,col,X,Y)=>{
        const k=row+6*col, active=k===j, picked=k%3===0 && k<=9;
        return rect(X,Y,63,34,active?ink:picked?tint:C.faint,picked?ink:'none',5,1.6)
          +text(X+31.5,Y+17,row+stride*col,22,active?C.paper:picked?ink:C.muted,'middle',picked?700:400);
      });
    }
    svg+=arrow(293,64+39*r,345,64+39*r,C.ink,2.5)
      +label(149,312,'B('+i+') = '+j,C.blue)+label(491,312,'A('+j+') = '+offset,C.teal)
      +text(320,347,'행 '+r+', 열 '+c+'   →   '+r+' + '+pitch+' × '+c+' = '+offset,20,C.ink);
    const note=i===2 ? (p?'인덱스 3 다음에는 6을 고른다. Padding 두 칸 때문에 실제 위치는 3에서 8까지 다섯 칸 이동한다.':'Padding이 없으면 인덱스 6의 offset은 6이다. 세 번 모두 같은 간격으로 이동한다.')
      :'테두리를 그린 네 칸의 행과 열은 그대로다. Offset은 차례로 0, 3, '+pitch+', '+(pitch+3)+'.';
    return {svg,note};
  }
});
