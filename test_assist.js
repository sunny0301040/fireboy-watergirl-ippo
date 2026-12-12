const test = require('node:test');
const assert = require('node:assert/strict');
const src = require('node:fs').readFileSync('firewater_state_reader.js','utf8');
const read = eval('('+src.slice(src.indexOf('function readLift'),src.indexOf('  const result = {'))+')');
function sample(index, touching=true, sensor=false, broken=false) {
  const devices=[20,22,30].map(id=>({id,raw_state:0,button:{position:{y:480}},body:{position:{y:400}}}));
  const bodies=devices.map(()=>({GetFixtureList:()=>true,GetType:()=>2}));
  const bindings=bodies.map((body,i)=>({entity:devices[i],object:{button:{body},body}}));
  const other=bodies[index], actor={GetContactList:()=>edge};
  const fixture=b=>({GetBody:()=>b,IsSensor:()=>sensor});
  const edge={other,contact:{IsTouching:()=>touching,IsEnabled:()=>true,
    GetFixtureA:()=>fixture(actor),GetFixtureB:()=>fixture(other)}};
  const pers1={body:actor},pers2={body:broken?{}:{GetContactList:()=>null}};
  const a={alive:true,body:{position:{x:1152,y:351},velocity:{y:0}}};
  return read({bindings,scale:-32,state:{pers1,pers2}},{fireboy:a,watergirl:a},devices,7);
}
test('physical button identity',()=>{assert.ok(sample(0).fireboy.upper);assert.ok(sample(1).fireboy.lower)});
test('rider needs contact',()=>{assert.ok(sample(2).fireboy.riding);assert.ok(!sample(2).watergirl.riding)});
test('inactive contact',()=>assert.ok(!sample(1,false).fireboy.lower));
test('sensor',()=>assert.ok(!sample(1,true,true).fireboy.lower));
test('unreadable partner',()=>assert.equal(sample(1,true,false,true),null));
