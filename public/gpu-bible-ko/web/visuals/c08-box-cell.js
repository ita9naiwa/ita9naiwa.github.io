GPUFigures.add({
  id:'c08-box-cell',
  title:'로컬 좌표 행 1, 열 2에는 어떤 입력 원소가 놓일까?',
  printCaption:'Box (3, 1, 2)는 (3, 128, 128)에서 시작한다. 한 행 아래, 두 열 오른쪽의 입력 (3, 129, 130)은 기본 shared memory layout에서 offset 66에 놓인다.',
  controls:[{label:'행 tile',min:0,max:1,initial:1},{label:'열 tile',min:0,max:3,initial:2}],
  height:340,
  render([m,k], {text,grid,arrow,rect,dot,C}){
    const r=128*m, c=64*k;
    let svg=text(153,20,'Batch 3  ·  256 × 256',20,C.ink,'middle',650)
      +text(487,20,'Box 모서리 (3, '+m+', '+k+')',20,C.blue,'middle',650);
    for(let i=0;i<4;i++){
      svg+=text(71+60*i,54,i*64,17,C.muted)+text(404+56*i,54,c+i,17,C.muted);
    }
    for(let i=0;i<2;i++)svg+=text(32,87+90*i,i*128,17,C.muted,'end');
    svg+=grid(41,72,4,2,60,90,(i,j,x,y)=>{
      const chosen=i===m&&j===k;
      return rect(x,y,58,88,chosen?C.sky:C.faint,chosen?C.blue:C.rule,3,chosen?2:1)
        +text(x+29,y+44,i+', '+j,18,chosen?C.blue:C.muted,'middle',600);
    });
    svg+=dot(46+60*k,77+90*m,5,C.blue)+arrow(290,160,324,160,C.blue,2.5);
    for(let i=0;i<3;i++)svg+=text(366,101+60*i,r+i,17,C.muted,'end');
    svg+=grid(376,72,4,3,56,60,(i,j,x,y)=>{
      const origin=i===0&&j===0, target=i===1&&j===2;
      return rect(x,y,54,58,target?C.mint:C.sky,origin?C.blue:target?C.teal:'none',3,2)
        +text(x+27,y+29,64*i+j,19,target?C.teal:C.blue,'middle',650);
    });
    svg+=text(320,279,'Box 원점    (3, '+m+', '+k+') × (1, 128, 64) = (3, '+r+', '+c+')',20,C.blue,'middle',600)
      +text(320,315,'입력 (3, '+(r+1)+', '+(c+2)+')    →    offset 1 × 64 + 2 = 66',21,C.teal,'middle',650);
    return {svg,note:'두 격자 바깥의 숫자는 입력 좌표다. 오른쪽 격자는 shared memory의 offset이다. Box를 바꾸면 원점은 이동하지만 복사본의 행 stride는 계속 원소 64개다.'};
  }
});
