GPUFigures.add({
  id:'c02-padded-columns',
  title:"마지막 쓰기 위치는 어디일까?",
  printCaption:"열 네 개에 값 두 개씩이면 여덟 칸이 필요하다. Stride가 3이면 2, 5, 8번 칸이 비고 마지막 쓰기는 10번 칸에 이른다.",
  controls:[{"label":"열 stride","options":["2","3","4"],"initial":1}],
  height:212,
  render([p],{text,rect,block,line,C}){
    const stride=p+2,n=3*stride+2,w=602/n;
    let svg=text(320,19,'열 stride '+stride+'     ·     값 8개     ·     '+n+'칸',21,C.ink,'middle',650);
    for(let i=0;i<n;i++){
      const j=Math.floor(i/stride),x=19+i*w,used=i%stride<2;
      const tint=j%2?C.mint:C.sky,color=j%2?C.teal:C.blue;
      if(i%stride===0)svg+=text(x+w-2,60,'열 '+j,18,color,'middle',600);
      svg+=block(x,79,w-4,49,i,used?tint:C.faint,used?color:C.muted,21);
      if(!used)svg+=line(x+6,122,x+w-10,122,C.muted,2,'4 3');
    }
    const end=19+8*w-4;
    svg+=line(19,145,end,145,C.blue,2)+line(19,137,19,151,C.blue,2)+line(end,137,end,151,C.blue,2)
      +text((end+19)/2,174,'8칸 할당',19,C.blue,'middle',600);
    if(n>8)svg+=rect(end+3,75,622-end,57,'none',C.red,5,2)
      +text((end+624)/2,174,'범위 초과',18,C.red,'middle',600);
    return {svg,note:'마지막 열의 시작 위치는 '+3*stride+', 끝 위치는 '+(n-1)+'. 전체 길이에 포함되는 빈칸은 열과 열 사이의 것뿐이다.'};
  }
});
