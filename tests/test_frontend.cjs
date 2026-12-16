
const fs=require('fs'),vm=require('vm'),assert=require('assert');
const code=fs.readFileSync('web/app.js','utf8');
const sandbox={console,document:{getElementById:()=>({})}};
vm.createContext(sandbox);
vm.runInContext(code.slice(0,code.indexOf("$('en').onclick=")),sandbox);
sandbox.csv=fs.readFileSync('site_dist/data/output/public_transport_score_grid.csv','utf8');
sandbox.geo=JSON.parse(fs.readFileSync('site_dist/data/output/grid_geometry.json','utf8'));
const result=vm.runInContext('normalize(csv,geo)',sandbox);
assert.equal(result.length,sandbox.geo.length);
assert(result.length>0);
assert(result.every(r=>r.relative>=0&&r.relative<=1&&r.corners.length===4));
console.log('Frontend data checks passed: '+result.length+' rows');


// No toggle: only strictly positive scores are displayed.
const html=fs.readFileSync('web/index.html','utf8');
assert(!/show-min|zero-legend|type="checkbox"/.test(html));
assert(!/show-min|zero-legend|zeroShape|zeroRenderer/.test(code));
vm.runInContext(`
  const elements = {count:{}};
  document.getElementById=id=>elements[id];
  let created=0, fitCalls=0;
  map={fitBounds:()=>fitCalls++};
  layer={items:[],clearLayers(){this.items=[];}};
  const L={
    latLngBounds:()=>({extend(){},isValid:()=>true}),
    polygon:(coords,opts)=>({coords,opts,bindTooltip(){return this;},
      addTo(target){created++;target.items.push(this);return this;}})
  };
  rows=normalize(csv,geo);
`,sandbox);
function evaluate(code){return vm.runInContext(code,sandbox);}
for(const province of [...new Set(result.map(r=>r.province))]){
  const data=result.filter(r=>r.province===province);
  const positive=data.filter(r=>r.score>0).length;
  sandbox.testProvince=province;
  evaluate('selected=testProvince;draw();');
  assert.equal(evaluate('layer.items.length'),positive);
  const before=evaluate('created');
  evaluate('draw(false);');
  assert.equal(evaluate('created'),before);
  console.log(`${province}: ${positive} visible cells; no zero-score control.`);
}
