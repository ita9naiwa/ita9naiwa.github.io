GPUFigures.add({
  id:'c02-shape-tree',
  title:'중첩된 mode의 stride는 어떻게 구할까?',
  printCaption:'Shape 트리를 왼쪽에서 오른쪽으로 읽자. 앞선 모든 leaf의 크기를 곱하면 각 compact stride가 나온다. 다섯 크기를 모두 곱하면 128이다.',
  controls:[{label:'Leaf',options:['1','2','3','4','5'],initial:3}],
  height:280,
  render([selected], {text,dot,line,block,C}) {
    const sizes=[4,2,2,2,4], x=[78,199,320,441,562];
    let svg=text(320,17,'((4, 2), (2, (2, 4)))',21,C.ink,'middle',600,true);
    for(const [a,b,c,d] of [[320,36,138,68],[320,36,410,68],[138,68,78,147],[138,68,199,147],[410,68,320,147],[410,68,501,102],[501,102,441,147],[501,102,562,147]])svg+=line(a,b,c,d,C.rule,2);
    for (const [cx,cy] of [[138,68],[410,68],[501,102]])svg+=dot(cx,cy,5,C.ink);
    let product=1;
    for(let i=0;i<5;i++){
      svg+=block(x[i]-37,133,74,40,sizes[i],i===selected?C.blue:i<selected?C.sky:C.faint,i===selected?C.paper:C.ink,21);
      svg+=text(x[i],201,product,21,i===selected?C.teal:C.muted,'middle',i===selected?700:500);
      product*=sizes[i];
    }
    const prev=sizes.slice(0,selected);
    svg+=text(320,251,'Stride = '+(prev.length?prev.join(' × ')+' = ':'')+prev.reduce((a,b)=>a*b,1),22,C.teal,'middle',700);
    return {svg,note:'Leaf '+(selected+1)+'의 stride에는 다른 가지에 있더라도 왼쪽의 모든 leaf 크기가 반영된다. 첫 leaf의 stride는 1이다.'};
  }
});
