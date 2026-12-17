GPUFigures.add({
  id:'c02-input-fragments',
  title:"한 lane이 맡는 입력값은 무엇일까?",
  printCaption:"Lane 0은 A의 두 행과 B의 한 행에서 K축을 따라 같은 네 위치의 값을 갖는다. 두 번째 열 쌍은 첫 번째 쌍에서 여덟 열 뒤에 시작한다.",
  controls:[{"label":"Lane","min":0,"max":31,"initial":0}],
  height:375,
  render([lane],{grid,text,rect,line,C}){
    const i=Math.floor(lane/4),j=2*(lane%4);
    let svg=text(320,20,'Lane '+lane+'     ·     k = '+[j,j+1,j+8,j+9].join(', '),21,C.ink,'middle',650);
    for(let b=0;b<2;b++){
      const x=14+b*319,ink=b?C.teal:C.blue;
      svg+=text(x+143,59,b?'B   (n, k)':'A   (m, k)',20,ink,'middle',650);
      for(let c=0;c<16;c++){
        if(c%8===j)svg+=text(x+17+c*18,89,c+'–'+(c+1),17,ink,'middle',600);
      }
      svg+=grid(x,107,16,b?8:16,18,14,(r,c,X,Y)=>{
        const row=r%8===i,col=Math.floor((c%8)/2)===lane%4;
        return rect(X,Y,16,12,row&&col?ink:row||col?(b?C.mint:C.sky):C.faint,'none',2);
      })+line(x+143,101,x+143,b?223:332,C.muted,1,'4 3');
    }
    svg+=text(156,353,'행 '+i+', '+(i+8)+'    ·    값 8개',19,C.blue,'middle',600)
      +text(476,248,'행 '+i+'    ·    값 4개',19,C.teal,'middle',600)
      +text(476,295,'B offsets   ·   n + 8k',19,C.ink)
      +text(476,330,[j,j+1,j+8,j+9].map(k=>i+8*k).join(', '),20,C.teal,'middle',650);
    return {svg,note:'진한 칸을 맡는 lane은 '+lane+'. 행 번호는 lane 번호('+lane+')를 4로 나눈 몫이다. 나머지로 각 절반에서 어느 열 쌍을 쓸지 정한다.'};
  }
});
