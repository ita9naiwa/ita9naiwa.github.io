GPUFigures.add({
  id:'c06-address',full:'ch06-fig01',
  title:'Shared memory의 한 바이트는 어느 bank에 놓일까?',
  printCaption:'바이트 300은 word 75의 첫 바이트다. 4 B word를 32개씩 두 묶음 건너뛰면 11개가 남으므로 bank 11에 놓인다.',
  steps:['4 B word','Bank index','처음으로 돌아가기'],printStep:2,
  controls:[{label:'바이트 주소',min:0,max:383,initial:300}],
  height:250,
  render([a],{rect,block,text,grid,line,C},step){
    const word=a>>2,bank=word%32,row=Math.floor(word/32);
    let svg=text(12,21,'Word '+word,20,C.ink,'start',700)+text(625,21,'Byte '+(a%4)+' of 4',17,C.muted,'end');
    svg+=grid(90,47,4,1,116,47,(_,j,x,y)=>block(x,y,110,44,4*word+j,j===a%4?C.blue:C.sky,j===a%4?C.paper:C.blue,20));
    if(step===0) {
      svg+=text(320,142,'⌊'+a+' / 4⌋ = '+word,25,C.ink,'middle',600);
      svg+=text(320,188,'연속된 4바이트가 한 word를 이룬다.',18,C.muted);
    } else {
      const y=step===1?158:120;
      svg+=grid(95,y,32,step===1?1:3,16,28,(r,c,x,y)=>{
        const chosen=c===bank;
        return rect(x,y,14,24,chosen?(step===1||r===row?C.teal:C.mint):C.faint,'none',2);
      });
      if(step===2)for(let r=0;r<3;r++)svg+=text(83,y+28*r+12,'Set '+r,16,r===row?C.teal:C.muted,'end');
      svg+=text(320,226,'Word '+word+' mod 32  =  bank '+bank,21,C.teal,'middle',700);
    }
    return {svg,note:['주소를 한 바이트씩 옮겨 보자. 하위 두 비트가 다시 00이 될 때만 word가 바뀐다.',
      '한 행에는 왼쪽부터 0번으로 시작하는 bank가 32개 있다. 비트 2~6이 bank를 결정한다.',
      '128 B를 더하면 한 행 아래 같은 bank로 돌아온다. 한 번의 접근 phase에서 같은 열의 서로 다른 word는 같은 bank를 두고 경합한다.'][step]};
  }
});
