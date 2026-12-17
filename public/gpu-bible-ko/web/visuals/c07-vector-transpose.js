GPUFigures.add({
  id: 'c07-vector-transpose',
  title: 'A를 전치하면 thread 32의 읽기 위치가 어떻게 달라질까?',
  printCaption: 'Thread 32는 A의 행 16~23에서 값 여덟 개를 읽는다. dot = 3일 때 5단계에서는 shared memory offset의 간격이 float 여덟 개다. 6단계에서는 같은 값이 정렬된 float 네 개씩 두 묶음에 들어간다.',
  controls: [{label:'dot', min:0, max:7, initial:3}],
  height: 398,
  render([k], {text,rect,line,C}) {
    let svg='';
    const left=24, right=341;
    for (const [x0,label,pitch] of [[left,'5단계   ·   sA[row, '+k+']',8],[right,'6단계   ·   sA['+k+', row]',128]]) {
      const tr=pitch===128, xmid=x0+137;
      svg+=text(xmid,20,label,21,C.ink,'middle',650)
        +text(xmid,51,tr?'A의 행 16~23':'A의 열 0~7',18,C.muted);
      for(let i=0;i<8;i++) {
        const y=98+i*24;
        svg+=text(x0+29+i*31,76,tr?i+16:i,16,C.muted)
          +text(x0,y+11,tr?i:i+16,16,C.muted);
        for (let j=0;j<8;j++) {
          const row=tr?j:i, dot=tr?i:j, selected=dot===k;
          const color=row===1?C.orange:row<4?C.blue:C.teal;
          svg+=rect(x0+15+j*31,y,29,22,selected?color:C.faint,'none',2);
        }
      }
      svg+=text(xmid,311,tr?'Stride 1   ·   vector 2개':'Stride 8   ·   word 8개',19,tr?C.teal:C.blue,'middle',600);
    }
    // Each entry in the lower strip corresponds to the same A row above.
    for(let i=0;i<8;i++) {
      const x=111+64*i+(i>=4?9:0), color=i===1?C.orange:i<4?C.blue:C.teal;
      for(const [y,v] of [[347,(i+16)*8+k],[378,k*128+16+i]]) {
        svg+=rect(x,y-14,60,28,color)
          +text(x+30,y,v,19,C.paper,'middle',600);
      }
    }
    svg+=text(17,347,'5단계',18,C.ink,'start',600)
      +text(17,378,'6단계',18,C.ink,'start',600)
      +line(321,10,321,321,C.rule);
    const old=17*8+k, now=k*128+17;
    return {svg,note:'격자는 각 tile의 일부다. 띠에는 A의 행 순서대로 float offset을 나열했다. 주황색 원소 A[17, '+k+']의 offset 변화는 '+old+' → '+now+'이다.'};
  }
});
