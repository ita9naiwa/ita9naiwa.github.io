GPUFigures.add({
  id:'c17-thread-stride',
  title:'원소 9를 가져오는 thread는?',
  printCaption:'같은 BF16 배열을 두 방식으로 나눌 수 있다. 왼쪽 layout에서는 thread 1이 원소 9를 맡는다. 오른쪽에서는 thread 9가 맡고 다음 pass에서 원소 137을 읽는다.',
  controls:[{label:'원소 번호',options:['0','9','40','129','905'],initial:1}],
  height:375,
  render([choice],{text,rect,block,line,C}){
    const e=[0,9,40,129,905][choice];
    let svg=line(320,6,320,318);
    for(const [x,wide,ink,tint] of [[0,true,C.blue,C.sky],[320,false,C.teal,C.mint]]){
      const owner=wide?Math.floor(e/8):e%128;
      svg+=text(x+160,21,wide?'여덟 개씩':'Pass마다 하나씩',22,ink,'middle',700);
      const threads=[...new Set([0,1,9,owner])].sort((a,b)=>a-b);
      const dx=threads.length===4?73:96;
      const offset=x+160-threads.length*dx/2;
      threads.forEach((t,j)=>{
        const X=offset+dx*j;
        svg+=text(X+dx/2,57,'T'+t,19,t===owner?ink:C.muted,'middle',650);
        if(wide)svg+=rect(X+3,77,dx-6,236,t===owner?tint:C.faint,t===owner?ink:C.rule,6);
        for(let k=0;k<8;k++){
          const n=wide?t*8+k:t+128*k,Y=78+29.5*k,hit=n===e;
          if(!wide||hit) svg+=rect(X+4,Y,dx-8,27,hit?C.orange:t===owner?tint:C.faint,'none',4);
          svg+=text(X+dx/2,Y+13,n,19,hit?C.paper:t===owner?ink:C.muted,'middle',hit?700:500);
        }
      });
      svg+=text(x+160,346,wide?'Stride 1   ·   2 bytes':'Stride 128   ·   256 bytes',19,ink,'middle',600);
    }
    return {svg,note:'각 열은 thread 하나가 맡은 원소 여덟 개를 나열한다. 원소 '+e+'의 담당자는 왼쪽에서 thread '+Math.floor(e/8)+', 오른쪽에서 thread '+(e%128)+'이다. 선택한 thread만 표시했다.'};
  }
});
