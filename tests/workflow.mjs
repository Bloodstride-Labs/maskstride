import assert from 'node:assert/strict'
import {readFile} from 'node:fs/promises'
import {run} from '../tools/objects.mjs'
const raw=await readFile(new URL('../examples/input.pgm',import.meta.url))
const input=raw

const report=run(input,127)
assert.equal(report.count,8)
assert.equal(report.components,2)
assert.equal(report.outlines.length,2)
assert.equal(report.outlines[0].area,1)
assert.equal(run(input).count,8)
assert.equal(run(input,255).components,0)
assert.throws(()=>run(input.subarray(0,-1)))
assert.throws(()=>run(input,256))

for(const [ending,eol] of [['LF','\n'],['CRLF','\r\n']]){
  const header=Buffer.from(['P5','3 1','255',''].join(eol))
  for(const first of [10,13,32]){
    const pgm=Buffer.concat([header,Buffer.from([first,0,255])])
    const fixture=`${ending} header, first sample ${first}`
    assert.equal(run(pgm,first-1).count,2,fixture)
    assert.equal(run(pgm,first).count,1,fixture)
  }
  const truncated=Buffer.concat([header,Buffer.from([10])])
  assert.throws(()=>run(truncated,9),/Incorrect pixel count/,`${ending} header, truncated raster`)
}

for (const [ending, eol] of [['LF', '\n'], ['CRLF', '\r\n']]) {
  const header = Buffer.from(
    [
      'P5',
      '# comment before dimensions',
      '3 1',
      '# comment before maxval',
      '255',
      '',
    ].join(eol),
    'ascii'
  )
  const pgm = Buffer.concat([header, Buffer.from([35, 36, 255])])
  assert.equal(run(pgm, 35).count, 2, `Expected 2 foreground pixels at cutoff 35 (${ending})`)
  assert.equal(run(pgm, 34).count, 3, `Expected 3 foreground pixels at cutoff 34 (${ending})`)
}

console.log('maskstride workflow checks passed')

import {track} from '../tools/track.mjs'
import {loadVision} from '../site/vision.mjs'
const vision=await loadVision()
assert.deepEqual(report.objects.map(o=>o.centroid),[[.5,.5],[5.5,.5]])
const diagonal={width:2,height:2,data:Uint8Array.of(1,0,0,1)}
assert.equal(vision.measureComponents(diagonal,8).length,1)
const singles=vision.measureComponents(diagonal,4)
assert.deepEqual(singles[1],{id:2,area:1,box:[1,1,1,1],centroid:[1,1]})
const ring={width:3,height:3,data:Uint8Array.of(1,1,1,1,0,1,1,1,1)}
assert.deepEqual(vision.measureComponents(ring),[{id:1,area:8,box:[0,0,3,3],centroid:[1,1]}])
const file=new URL('../examples/input.pgm',import.meta.url)
const events=await track([file,file],{cutoff:127})
assert.deepEqual(events.map(e=>e.event),['birth','birth','match','match','exit','exit'])
assert.equal(events[2].area,4)
console.log('Components, connectivity, holes and PGM trajectory checks passed')

// Keep the README example executable from a fresh checkout.
await import('../examples/first-run.mjs')
