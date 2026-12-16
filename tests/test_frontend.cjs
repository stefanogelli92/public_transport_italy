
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

// Exercise the actual draw function against a small Leaflet test double.
// The full historical dataset is used; no map tiles or network calls are needed.
vm.runInContext(`
  const elements = {'show-min':{checked:false},'zero-legend':{},count:{}};
  document.getElementById=id=>elements[id];
  const active=new Set();
  let created=0, cleared=0, fitCalls=0;
  map={hasLayer:s=>active.has(s),fitBounds:()=>fitCalls++};
  layer={items:[],clearLayers(){this.items=[];cleared++;}};
  const L={
    latLngBounds:()=>({extend(){},isValid:()=>true}),
    polygon:(coords,opts)=>{
      created++;
      return {coords,opts,bindTooltip(){return this;},
        addTo(target){if(target===map)active.add(this);else target.items.push(this);return this;},
        remove(){active.delete(this);return this;}};
    }
  };
  rows=normalize(csv,geo);
`,sandbox);
function evaluate(code){return vm.runInContext(code,sandbox);}
for(const province of [...new Set(result.map(r=>r.province))]){
  const data=result.filter(r=>r.province===province);
  const zeros=data.filter(r=>r.score===0).length;
  const positive=data.length-zeros;
  sandbox.testProvince=province;
  evaluate(`selected=testProvince;elements['show-min'].checked=false;draw();`);
  assert.equal(evaluate('layer.items.length'),positive);
  assert.equal(evaluate('active.size'),0);
  assert.equal(evaluate("elements['zero-legend'].hidden"),true);
  const before=evaluate('created');
  const fitBefore=evaluate('fitCalls');
  evaluate("elements['show-min'].checked=true;draw(false)");
  assert.equal(evaluate('active.size'),zeros?1:0);
  assert.equal(evaluate('zeroShape?.coords.length||0'),zeros);
  assert.equal(evaluate('created'),before+(zeros?1:0));
  assert.equal(evaluate('fitCalls'),fitBefore);
  assert.equal(evaluate("elements['zero-legend'].hidden"),!zeros);
  assert.equal(evaluate('layer.items.length'),positive);
  evaluate("elements['show-min'].checked=false;draw(false)");
  assert.equal(evaluate('active.size'),0);
  evaluate("elements['show-min'].checked=true;draw(false)");
  assert.equal(evaluate('created'),before+(zeros?1:0));
  console.log(`${province}: ${positive} nonzero cells, ${zeros} zero cells; toggle and layer reuse passed.`);
}
