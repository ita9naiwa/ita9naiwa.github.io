GPUFigures.add({
  id: 'c01-occupancy',
  title: '어떤 자원이 CTA를 하나 더 배치하지 못하게 할까?',
  printCaption: 'Thread마다 register 128개를 쓰면 256개 thread로 구성한 CTA 하나에 register 32,768개가 필요하다. CTA는 두 개만 들어가므로 전체 warp slot 64개 중 16개만 사용한다.',
  controls: [{label:'조건',options:['A · 128 regs','B · 64 regs','C · 48 KiB'],initial:0}],
  height: 264,
  render([k], {block,grid,rect,text,line,C}) {
    const [threads,registers,smem] = [[256,128,0],[256,64,0],[128,32,48]][k];
    const warps=threads/32;
    const limits=[Math.floor(65536/(registers*threads)),Math.floor(2048/threads),Math.floor(228/(smem+1)),32];
    const active=Math.min(...limits);
    let svg=text(12,18,threads+' threads × '+registers+' registers',18,C.ink,'start',600);
    svg+=text(625,18,smem+' KiB + 1 KiB per CTA',17,C.muted,'end');
    ['Registers','Threads','SMEM','CTA slots'].forEach((label,i)=>{
      const y=59+37*i, cap=limits[i], binding=cap===active;
      svg+=text(12,y,label,17,binding?C.orange:C.muted,'start',binding?700:500);
      for(let j=0;j<8;j++) svg+=rect(114+25*j,y-12,22,24,j>=cap?C.faint:binding?C.orange:C.sky,'none',3);
      svg+=text(328,y,cap>8?'8+':cap,17,binding?C.orange:C.muted,'start',600);
    });
    svg+=line(377,43,377,208);
    svg+=grid(410,46,8,8,25,20,(r,c,x,y)=>{
      const b=Math.floor((r*8+c)/warps);
      return rect(x,y,22,17,b>=active?C.faint:b%2?C.teal:C.blue,'none',2);
    });
    svg+=text(182,229,active+'개 CTA 수용',20,C.orange,'middle',700);
    svg+=text(508,229,active*warps+' / 64 warps',20,C.blue,'middle',700);
    return {svg,note:'가장 짧은 주황색 줄이 상한을 정한다. 오른쪽의 색칠한 칸 하나가 warp 하나다. 이때 이론상 occupancy는 '+(active*warps/64*100)+'%다.'};
  }
});
