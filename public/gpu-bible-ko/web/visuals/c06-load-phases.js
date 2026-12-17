GPUFigures.add({
  id: 'c06-load-phases',
  title: '128 B phase 하나로 몇 개 lane을 처리할 수 있을까?',
  printCaption: 'Lane당 16 B를 읽으면 warp가 네 phase로 나뉜다. Lane 3과 19는 서로 다른 phase에서 bank 12~15를 사용하므로 서로를 지연시키지 않는다.',
  controls: [{label: 'Lane당 바이트 수', options: ['4','8','16'], initial: 2}],
  height: 320,
  render([width], {rect, text, line, C}) {
    const words=1<<width, count=32/words;
    const colors=[C.blue,C.teal,C.purple,C.blue], fills=[C.sky,C.mint,C.lilac,C.sky];
    let svg = text(18,19,'Lane',19,C.ink,'start',650);
    for(let lane=0; lane<32; ++lane) {
      const phase=Math.floor(lane/count), x=86+lane*16.6, focus=lane===3 || lane===19;
      svg+=rect(x,36,15,22,focus ? C.orange : colors[phase],'none',2);
      if (focus || [0,8,16,24,31].includes(lane))
        svg+=text(x+7,19,lane,17,focus ? C.orange : C.muted,'middle',650);
    }
    svg+=text(18,90,'Phase',18,C.ink,'start',600)
      +text(170,90,'Lanes',18,C.ink,'middle',600)
      +text(430,90,'32 banks  ×  4 B',19,C.ink,'middle',600);
    const dy=164/words;
    for(let p=0; p<words; ++p) {
      const mid=110+(p+.5)*dy, h=Math.min(52,dy-6);
      svg+=text(46,mid,p,19,colors[p],'middle',650)
        +text(170,mid,(p*count)+'–'+(p*count+count-1),19,colors[p],'middle',650);
      for(let k=0;k<count;++k) {
        const first=k*words, id=k+p*count, on=id===3 || id===19;
        const x=238+first*12;
        svg+=rect(x,mid-h/2,words*12-2,h,on?C.orange:fills[p],on?C.orange:colors[p],3);
        for (let j=1;j<words;++j) if(!on)
          svg+=line(x+j*12-1,mid-h/2,x+j*12-1,mid+h/2,C.rule,1);
        if(on && words===4) svg+=text(x+23,mid,id,18,C.paper,'middle',700);
      }
    }
    svg+=text(320,297, '32 lanes × '+(4*words)+' B = '+(128*words)+' B   ·   '+words+' phase'+(words>1?'s':''),21,C.ink,'middle',700);
    const note=width===0?'강조한 두 lane이 한 phase에서 서로 다른 bank를 요청한다.':
      'Lane 3과 19가 모두 bank '+(3*words)+'–'+(4*words-1)+'를 사용한다. 두 lane의 phase는 각각 0과 '+Math.floor(19/count)+'이다. 각 phase는 모든 bank를 한 번씩 사용한다.';
    return {svg,note};
  }
});
