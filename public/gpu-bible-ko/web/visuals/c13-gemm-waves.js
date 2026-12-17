GPUFigures.add({
  id: 'c13-gemm-waves',
  title: '네 번째 wave에서 쉬는 SM은 얼마나 될까?',
  printCaption: '모든 block의 실행 시간이 같다면 SM 148개다. 마지막 wave에서 block 512개를 처리하는 데 wave 네 번이 필요하다. 마지막 wave는 SM 68개를 쓰고 80개를 비워 둔다. 전체 네 wave의 slot 중 13.5%에 해당한다.',
  controls: [{label: 'Grid 크기', min: 444, max: 592, initial: 512, suffix:' blocks'}],
  height: 345,
  render([count], {rect, line, text, C}) {
    const waves = Math.ceil(count/148), idle = waves*148-count;
    let svg = text(20, 23, 'SM당 block 하나', 20, C.ink, 'start', 650)
      + text(620, 23, count+' / 148 = '+(count/148).toFixed(2)+' waves', 20, C.ink, 'end', 650);
    for (let w=0; w<waves; w++) {
      const x = 17+153*w, busy = Math.min(148, count-148*w), free = 148-busy;
      svg += text(x+72, 65, 'Wave '+(w+1), 19, C.muted, 'middle', 600)
        + rect(x, 87, 146, 148, C.sand, C.rule, 0)
        + rect(x, 87+free, 146, busy, C.teal, 'none', 0);
      if (free>0) {
        if (free>=32) svg += text(x+73, 87+free/2, free+' idle', 19, C.orange, 'middle', 650);
        if (busy>=32) svg += text(x+73, 235-busy/2, busy+' busy', 19, C.paper, 'middle', 650);
      } else svg += text(x+73, 161, '148 busy', 19, C.paper, 'middle', 650);
      svg += text(x+73, 260, (w*148+busy)+' done', 18, C.muted, 'middle', 600);
    }
    svg += line(16, 285, 624, 285, C.rule)
      + text(320, 315, idle+' idle slots / '+(148*waves)+' total = '+(100*idle/(148*waves)).toFixed(1)+'% unused', 21, C.ink, 'middle', 650);
    return {svg, note: count===444 ? 'Wave 세 번이 SM 148개를 모두 채운다. Block 하나만 더 있어도 네 번째 wave가 필요하다.'
      : '막대 아래 숫자는 누적 개수다. Wave 세 번으로 block 444개를 처리한다. 남은 block 수는 '+(count-444)+' '+(count===445?'개다. 마지막 wave에서':'개다. 마지막 wave에서')+' '+(count-444)+(count===445?'개의 SM':'개의 SM')+'을 전체 실행 시간의 마지막 1/4 동안 사용한다. 이 모델은 모든 block의 실행 시간이 같다고 가정한다.'};
  }
});
