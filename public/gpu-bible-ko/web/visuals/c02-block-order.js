GPUFigures.add({
  id:'c02-block-order',
  title:"다음 행은 어느 block에서 가져올까?",
  printCaption:"열 0에서 blocked layout은 한 block의 두 행을 모두 가져온 뒤 다음 block으로 넘어간다. Raked layout은 각 block의 첫 행을 차례로 가져온다. 양쪽 모두 block 열 0에 속한 내부 열 다섯 개를 표시한다.",
  controls:[{"label":"열","min":0,"max":19,"initial":0}],
  height:340,
  render([c],{text,grid,block,rect,C}){
    let svg='';
    for(let k=0;k<2;k++){
      const x=12+322*k;
      const b=k?c%4:Math.floor(c/5),n=k?Math.floor(c/4):c%5;
      svg+=text(x+146,18,k?'Raked':'Blocked',21,C.ink,'middle',650)
        +text(x+146,49,'열 '+c+'    ·    block 열 '+b,18,C.muted);
      svg+=grid(x,75,5,6,59,38,(r,j,X,Y)=>{
        const i=k?r%3:Math.floor(r/2),a=k?Math.floor(r/3):r%2;
        const ink=[C.blue,C.teal,C.purple][i],tint=[C.sky,C.mint,C.lilac][i];
        return block(X,Y,55,34,30*b+10*i+5*a+j,j===n?ink:tint,j===n?C.paper:ink,19);
      });
      svg+=text(x+146,320,'내부 열 '+n,18,C.ink);
    }
    return {svg,note:'양쪽 그림은 각각 한 block 열의 내부 열 다섯 개를 보여 준다. 색이 같으면 같은 block이다. 진한 칸을 모아 만든 열의 전체 행렬 내 번호는 '+c+'.'};
  }
});
