GPUFigures.add({
  id:'c06-compose',
  title:'같은 swizzle이 바꾸는 비트는?',
  steps:['선형화','XOR','다시 조립'],printStep:2,
  printCaption:'Row-major에서 (5, 18)은 FP16 원소 338이다. 5와 2의 XOR 결과가 7이므로 새 offset은 원소 단위로 5 × 64 + 7 × 8 + 2 = 378이다.',
  controls:[{label:'Layout',options:['Row-major','Column-major'],initial:0}],
  height:244,
  render([column],{text,grid,block,arrow,line,C},step){
    const x=column?5+8*18:64*5+18;
    const key=x>>6, field=x>>3&7, z=field^key, y=x^(key<<3);
    let svg=text(320,20,'(5, 18)   →   '+(column?'5 + 8 × 18':'64 × 5 + 18')+' = '+x+' elements',20,C.ink,'middle',600);
    ['Key','Chunk','Chunk 내부'].forEach((v,i)=>{
      const cx=121+199*i;
      svg+=text(cx,64,v,17,C.muted);
      const bits=(n,y,fill,fg)=>grid(cx-82,y,3,1,56,41,(_,j,sx)=>block(sx,y,53,40,(n>>(2-j))&1,fill,fg,21));
      svg+=bits([key,field,x&7][i],84,[C.sky,C.sand,C.faint][i],[C.blue,C.orange,C.ink][i]);
      if(step===2||step===1&&i===1)svg+=bits([key,z,x&7][i],147,i===1?C.mint:C.faint,i===1?C.teal:C.muted);
    });
    svg+=text(320,218,['3비트씩 세 필드 읽기',field+' XOR '+key+' = '+z,'새 offset = '+y+' FP16 elements'][step],20,C.teal,'middle',700);
    return {svg,note:['논리 좌표는 고정된다. Layout을 바꾸면 비트를 섞기 전의 선형 offset이 달라진다.',
      '가운데 세 비트만 바뀐다. 새 값은 원래 chunk 번호와 상위 세 비트를 XOR한 결과다.',
      '상위 필드와 하위 필드는 그대로다. 같은 XOR을 다시 적용하면 원래 원소의 offset이 복원된다.'][step]};
  }
});
