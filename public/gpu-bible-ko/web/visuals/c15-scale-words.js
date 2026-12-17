GPUFigures.add({
  id: 'c15-scale-words',
  title: '두 번째 scale 읽기는 어디서 시작할까?',
  printCaption: 'K = 96 명령어 두 개가 scale 12 byte를 쓴다. Word 1의 처음 2 byte는 첫 명령어가 쓰고 마지막 2 byte는 두 번째 명령어가 쓴다.',
  controls:[{label:'명령어당 K',options:['64','96'],initial:1}],
  height:217,
  render([wide],{text,block,rect,C}){
    const n=wide?6:4;
    let svg=text(320,20,'값 192개 · scale당 16개 · 12 byte',20,C.ink,'middle',650);
    for(let j=0;j<3;j++)
      svg+=text(120+200*j,57,'Word '+j,19,C.muted,'middle',600)
        +rect(22+j*200,74,196,50,C.paper,C.muted,4,1.5);
    for(let b=0;b<12;b++){
      const i=Math.floor(b/n),ink=[C.blue,C.teal,C.purple][i];
      svg+=block(26+50*b,78,38,42,b,ink,C.paper,19);
      if(b%n===0)svg+=block(22+b*50,130,n*50-4,37,'Instruction '+(i+1),[C.sky,C.mint,C.lilac][i],ink,19);
    }
    svg+=text(320,193,wide?'두 번째 읽기는 word 1의 byte 2에서 시작':'명령어마다 word 하나를 전부 사용',19,C.ink,'middle',600);
    return {svg,note:wide?'두 번째로 읽을 때 두 피연산자의 scale ID가 모두 0에서 2로 바뀐다.':'값 64개를 처리하는 단계마다 4 byte의 scale을 쓴다. 세 번 모두 word 안의 byte 0부터 읽는다.'};
  }
});
