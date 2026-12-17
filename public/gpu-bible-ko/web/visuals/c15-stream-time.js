GPUFigures.add({
  id: 'c15-stream-time',
  title: '두 번째 stream은 언제 시간을 절약할까?',
  printCaption: 'Graph replay에서 두 번째 stream을 쓰면 token 1개에서 14.2 µs를 아끼고 512개에서 29.6 µs가 더 들며 2,048개에서 17.7 µs를 아낀다. 각 막대는 B300에서 stream 하나를 쓴 시간에서 둘을 쓴 시간을 뺀 값이다.',
  controls:[{label:'실행 방식',options:['Eager','Graph replay'],initial:1}],
  height:329,
  render([graph],{text,rect,line,C}){
    const samples=[
      [1,1052.9,1097.4,105.6,91.4],
      [8,1072.9,1102.1,162.9,148.5],
      [32,1200.7,1239.1,199.3,192.7],
      [128,1234.6,1269.3,238.8,235.1],
      [512,1236.0,1272.6,287.9,317.5],
      [2048,1244.3,1277.8,565.2,547.5]
    ];
    const zero=411;
    let svg=text(16,21,graph?'Graph replay':'Eager execution',21,C.ink,'start',650)
      +text(624,21,'Stream 1개 − 2개 (µs)',19,C.muted,'end')
      +text(16,63,'Token 수',18,C.ink,'start',600)
      +text(zero-18,63,'두 개가 느림',18,C.orange,'end',600)
      +text(zero+18,63,'두 개가 빠름',18,C.teal,'start',600);
    samples.forEach(([n,e1,e2,g1,g2],i)=>{
      const y=98+i*40,d=graph?g1-g2:e1-e2,ink=d>0?C.teal:C.orange,x=zero+d*5;
      svg+=text(79,y,n.toLocaleString('en-US'),19,C.ink,'end')
        +rect(Math.min(x,zero),y-11,Math.abs(x-zero),22,ink,'none',2)
        +text(x+(d>0?9:-9),y,(d>0?'+':'−')+Math.abs(d).toFixed(1),18,ink,d>0?'start':'end',600);
    });
    svg+=line(zero,78,zero,318,C.ink,1.5);
    return {svg,note:graph?'Token 512개에서 graph 실행 시간은 stream 두 개일 때 317.5 µs, 하나일 때 287.9 µs였다.':'Eager 모드에서는 측정한 모든 batch 크기에서 stream 추가 시 시간이 더 들었다.'};
  }
});
