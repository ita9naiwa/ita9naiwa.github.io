GPUFigures.add({
  id: 'c07-rectangular-store',
  title: '출력 배치에서 어느 지점에 다음 행으로 넘어갈까?',
  printCaption: '작은 직사각형 하나가 C의 8행 4열을 덮는다. 8로 나누면 thread 8이 너무 일찍 다음 tile 행으로 넘어간다. 32로 나누면 첫 store 위치가 행 0, 열 32가 된다.',
  controls: [{label:'Thread ID',min:0,max:255,initial:8}],
  height: 312,
  render([tid], {rect,text,line,arrow,C}) {
    let svg=text(320,16,'Thread '+tid+'   ·   64 × 128 출력',21,C.ink,'middle',650);
    // Show the same 8-by-32 rectangle of in-bounds tiles for both mappings.
    for (const [x0,divisor,color,fill] of [[16,8,C.red,C.sky],[336,32,C.teal,C.mint]]) {
      const cx=x0+144, tr=Math.floor(tid/divisor),tc=tid%divisor;
      const valid=tr<8;
      svg+=text(cx,52,divisor+'개 thread tile/행',19,color,'middle',650)
        +text(cx,84,'C['+(tr*8)+', '+(tc*4)+']',21,valid?C.orange:C.red,'middle',700);
      for(let i=0;i<8;i++) {
        for(let j=0;j<32;j++) {
          const hit=i===tr && j===tc;
          const cell=hit?C.orange:j>=divisor?C.rose:fill;
          svg+=rect(x0+9*j,107+i*18,8,17,cell,'none',1);
        }
      }
      if(valid) svg+=rect(x0+9*tc-1,106+18*tr,10,19,'none',C.orange,1,1.5);
      else svg+=arrow(x0+9*tc+4,253,x0+9*tc+4,267,C.red,2);
      if(divisor===8) {
        svg+=line(x0+72,106,x0+72,251,C.red,1.5)
          +text(x0+180,166,'열 32~127',19,C.red,'middle',650)
          +text(x0+180,194,'쓰기 누락',19,C.red);
      }
      svg+=text(cx,285,valid ? (divisor===8 ? 'Thread 64개만 유효' : 'Thread 256개 모두 유효') : 'Store 32개 모두 범위 밖',19,color,'middle',650);
    }
    return {svg, note:'주황색은 선택한 tile이다. Thread '+tid+'의 시작 위치는 기존 제수로 계산하면 행 '+(8*Math.floor(tid/8))+', 수정한 제수로 계산하면 행 '+(8*Math.floor(tid/32))+'이다. 마지막 유효 행은 63이다.'};
  }
});
