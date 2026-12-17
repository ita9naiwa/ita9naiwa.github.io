GPUFigures.add({
  id:'c02-row-split',
  title:"다음 행으로 이동할 때 offset이 줄어드는 이유",
  printCaption:"좌표 (2,1)은 A의 두 번째 열에서 인덱스 7을 선택한다. Offset은 10이다. View에서 두 행씩 묶은 각 쌍은 A의 서로 다른 열에서 값을 가져온다.",
  controls:[{"label":"행","min":0,"max":3,"initial":2},{"label":"열","min":0,"max":2,"initial":1}],
  height:337,
  render([m,n],{text,grid,block,arrow,C}){
    const j=m*3+n,offset=i=>8*(i%6)+2*Math.floor(i/6);
    const cell=(x,y,i,v,w,h)=>{
      const color=i<6?C.blue:C.teal;
      return block(x,y,w-4,h-4,v,i===j?color:i<6?C.sky:C.mint,i===j?C.paper:color,20);
    };
    let svg=text(320,17,'좌표 ('+m+', '+n+')     →     index '+j+'     →     offset '+offset(j),21,C.ink,'middle',650);
    svg+=text(97,60,'Index B(m, n)',19,C.ink,'middle',600)
      +text(320,60,'A의 offset',19,C.ink,'middle',600)
      +text(543,60,'Offset A(B(m, n))',19,C.ink,'middle',600);
    for(let k=0;k<2;k++){
      svg+=grid(12+446*k,104,3,4,58,43,(r,c,x,y)=>{
        const i=r*3+c;
        return cell(x,y+(r>=2?6:0),i,k?offset(i):i,58,43);
      });
    }
    svg+=grid(248,84,2,6,74,37,(r,c,x,y)=>cell(x,y,r+6*c,offset(r+6*c),74,37))
      +arrow(192,191,238,191,C.muted,2)+arrow(402,191,448,191,C.muted,2);
    svg+=text(320,318,'열 '+n+'    ·    view의 offset     ·     '+[0,1,2,3].map(r=>offset(r*3+n)).join('   →   '),19,C.ink);
    return {svg,note:'열 '+n+'에서 첫 이동은 24를 더한다. 이어서 A의 열이 바뀌며 offset이 22칸 줄고, 마지막 이동에서 다시 24를 더한다.'};
  }
});
