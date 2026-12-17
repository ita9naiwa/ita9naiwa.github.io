GPUFigures.add({
  id: 'c11-output-entry',
  title: 'O[997, 2]에 기여하는 입력은?',
  printCaption: 'Query 997과 key j가 score 하나를 정한다. Softmax는 행 전체를 사용해 key j의 가중치를 정한다. 출력 열마다 같은 가중치와 V의 서로 다른 열을 곱한다.',
  controls: [
    {label:'Key j',options:['0','1','2','997','8191'],initial:3},
    {label:'출력 열',options:['0','1','2','3'],initial:2}
  ],
  height: 333,
  render([k,c], {text,rect,line,arrow,C}) {
    const keys=[0,1,2,997,8191], j=keys[k], cx=i=>133+i*109;
    let svg=text(320,19,'Q[997, :]  ·  K['+j+', :]  /  √d   =   S[997, '+j+']',21,C.ink,'middle',650)
      +text(13,62,'Key',19,C.muted,'start',600)
      +text(13,102,'Scores',18,C.ink,'start',600)
      +text(13,187,'Weights',18,C.ink,'start',600)
      +text(13,239,'V[:, '+c+']',19,C.teal,'start',600);
    keys.forEach((id,i)=>{
      const x=cx(i), focus=i===k;
      svg+=text(x,62,id,19,focus?C.blue:C.muted,'middle',focus?700:500)
        +rect(x-41,84,82,36,focus?C.blue:C.sky)
        +text(x,102,'S',20,focus?C.paper:C.blue,'middle',650)
        +rect(x-41,169,82,36,focus?C.blue:C.sky)
        +text(x,187,'P',20,focus?C.paper:C.blue,'middle',650)
        +text(x,213,'×',17,C.muted)
        +rect(x-41,221,82,36,focus?C.teal:C.mint)
        +text(x,239,'V',20,focus?C.paper:C.teal,'middle',650)
        +line(x,257,x,273,C.teal,2);
      if(i>=3) for (const y of [62,102,187,239]) svg+=text(x-54,y,'…',18,C.muted);
    });
    svg+=rect(92,126,518,37,C.faint)
      +text(351,144,'Key 8,192개 전체에 대한 softmax',19,C.ink,'middle',600)
      +line(133,273,569,273,C.teal,2)+arrow(351,273,351,294,C.teal)
      +text(320,310,'O[997, '+c+']  =  곱 8,192개의 합',21,C.ink,'middle',650);
    return {svg,note:'강조한 항은 P[997, '+j+'] × V['+j+', '+c+']이다. O의 다른 열에서도 재사용하는 값은 P[997, '+j+']이다.'};
  }
});
