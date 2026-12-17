GPUFigures.add({
  id: 'c05-carry',
  title: '마지막 1이 합을 어떻게 바꿀까?',
  printCaption: '첫 쌍은 반올림으로 a = 16,777,216까지 내려간다. 짝이 없는 마지막 1은 네 단계를 그대로 통과한 뒤 5단계에서 a + 14를 a + 16으로 올린다.',
  controls:[{label:'a 뒤의 1 개수',min:14,max:16,initial:16}],
  height:353,
  render([n],{text,rect,line,C}){
    const a=2**24;
    let row=[a,...Array(n).fill(1)];
    const xAt=(level,i)=>i===0?144:Math.min(594,162+54*i*2**(level-1));
    let svg=text(16,21,'FP32  ·  a = 16,777,216',20,C.ink,'start',650)
      +text(624,21,n+'개 · a 뒤의 1',19,C.muted,'end');
    for(let level=1;row.length>1;level++){
      const y=66+(level-1)*54;
      const next=[];
      svg+=text(16,y,'Level '+level,18,C.muted,'start',600);
      for(let i=0;i<row.length;i+=2){
        const carry=i+1===row.length;
        const exact=row[i]+(carry?0:row[i+1]),v=Math.fround(exact);
        const x=xAt(level,i/2),fill=carry?C.sand:v!==exact?C.lilac:C.sky;
        if(level>1){
          for(let j=i;j<=i+1 && j<row.length;j++)
            svg+=line(xAt(level-1,j),y-37,x+(carry?0:j===i?-7:7),y-17,carry?C.orange:C.muted,1.5);
        }
        const w=i?42:82;
        svg+=rect(x-w/2,y-17,w,34,fill)
          +text(x,y,i?v:v===a?'a':'a + '+(v-a),19,carry?C.orange:v!==exact?C.purple:C.blue,'middle',650);
        next.push(v);
      }
      if(level===4)svg+=text(360,y,n===16?'마지막 1의 짝이 없음':'마지막 쌍 합산',18,C.muted,'start');
      row=next;
    }
    svg+=line(16,309,624,309)+text(16,330,'반올림',18,C.purple,'start',650)+text(147,330,'다음 단계로 전달',18,C.orange,'start',650)
      +text(624,330,'Sum = a + '+(row[0]-a),20,C.ink,'end',650);
    return {svg,note:'정확한 합은 a + '+n+'. 최종 FP32 오차는 '+(row[0]-a-n)+'.'+(n===16?' 마지막 반올림이 처음 반올림의 오차를 상쇄한다.':'')};
  }
});
