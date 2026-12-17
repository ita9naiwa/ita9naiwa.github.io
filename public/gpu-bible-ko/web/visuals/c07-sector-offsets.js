GPUFigures.add({
  id: 'c07-sector-offsets',
  title: '이웃한 lane 세 개의 load에는 sector가 몇 개 필요할까?',
  printCaption: 'k = 3일 때 첫 kernel에서 이웃한 lane 세 개는 서로 다른 sector 세 개에서 A를 읽는다. 두 번째 kernel의 B 값 세 개는 한 sector에 들어간다. Offset은 행렬 시작점부터 FP32 원소 단위로 센다.',
  controls: [{label:'k', min:0, max:7, initial:3}],
  height: 368,
  render([k], {rect,text,line,C}) {
    let svg = text(12,19,'1단계   ·   A의 k = '+k,21,C.blue,'start',700)
      + text(627,19,'한 칸에 float 8개 (32 B)',18,C.muted,'end')
      + text(627,205,'Float 단위 offset',18,C.muted,'end');
    const colors = [C.blue,C.orange,C.teal];
    // Three different sectors above, three distinct words in the same sector below.
    for(let i=0;i<3;i++) {
      const lane=16+i, x=110+210*i, color=colors[i];
      svg += text(x,56,'Lane '+lane+'   C['+lane+', 2]',18,C.ink,'middle',600)
        + text(x,86,'A['+lane+', '+k+']',19,color,'middle',700)
        + rect(x-93,105,186,36,C.paper,C.muted,3,1.5)
        + text(x,162,lane*4096+k,20,color,'middle',650)
        + text(x,238,'Lane '+(1+i)+'   C[17, '+(1+i)+']',18,C.ink,'middle',600)
        + text(x,267,'B['+k+', '+(i+1)+']',19,color,'middle',700);
      for(let j=0;j<8;j++) {
        svg += rect(x-87+22*j,110,20,26,j===k?color:C.faint,'none',1);
      }
    }
    svg += line(12,184,628,184)
      + text(12,205,'2단계   ·   B의 k = '+k,21,C.teal,'start',700)
      + rect(16,286,608,36,C.paper,C.muted,3,1.5);
    for(let j=0;j<8;j++) {
      const color=colors[j-1];
      svg += rect(21+75*j,291,73,26,color||C.faint,'none',1);
      svg += text(57.5+75*j,304,k*4096+j,18,color?C.paper:C.muted,'middle',color?650:400);
    }
    svg += text(320,346,'나머지 다섯 word는 lane 0과 4~7이 쓴다.',18,C.muted);
    return {svg,note:'주황색은 C[17, 2]를 위한 load다. A의 offset 차이는 float 4,096개, 즉 sector 512개다. B의 offset 차이는 float 하나다. 두 행렬 모두 sector 경계에서 시작한다.'};
  }
});
