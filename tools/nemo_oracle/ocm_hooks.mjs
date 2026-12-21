// Exercise the installed OCM library read-only with invented rows, never a client session.
import assert from 'node:assert/strict'
import { mkdtempSync, readFileSync, rmSync } from 'node:fs'
import { homedir, tmpdir } from 'node:os'
import { join } from 'node:path'
import { pathToFileURL } from 'node:url'
const { ContextStore, atomic } = await import(pathToFileURL(join(homedir(), '.config/opencode/lib/ocm.js')))
const root = mkdtempSync(join(tmpdir(), 'd9-hooks-'))
try {
  const store = new ContextStore(root)
  const model = { providerID:'fixture', id:'local' }
  const s = { id:'ses_d9fixture', model }
  const rows = [{type:'user', id:'msg_first', text:'task'}]
  const messages = [{role:'user', id:'msg_first', content:[{type:'text', text:'task'}]}]
  const file = join(root, s.id, 'memory.json')
  const edit = changes => atomic(file, {...JSON.parse(readFileSync(file)), ...changes})
  const request = (kind='primary') => store.prepare(s, rows, {messages,model},kind)
  const step = id => {
    rows.push({id, type:'assistant', model, time:{completed:1}, finish:'stop', content:[{type:'text',text:id}]})
    messages.push({id, role:'assistant', content:[{type:'text',text:id}]})
  }
  step('msg_early'); step('msg_late')
  const full = request().messages
  edit({exclude:['msg_late']})
  assert.deepEqual(request().messages, full.slice(0,2))
  assert.equal(store.reject(s.id),true)
  assert.equal(store.reject(s.id),false)
  const retry = request()
  assert.equal(retry.status,'provider-rejected')
  assert.deepEqual(retry.messages,full)
  edit({exclude:['msg_early']})
  request()
  const rollback = request()
  assert.equal(rollback.status,'rolled-back')
  assert.deepEqual(rollback.messages,full)
  edit({exclude:['msg_early'], notes:'carry'})
  request(); step('msg_confirm')
  const accepted = request()
  assert.equal(accepted.status,'accepted')
  assert(accepted.messages[1].content[0].text.endsWith('carry'))
  for (const status of ['failed','completed']) {
    const marker = {id:'msg_'+status,type:'compaction',status:'running'}
    rows.push(marker)
    assert.deepEqual(request('compaction').messages,accepted.messages)
    marker.status = status
    store.finish(s, rows, true)
    const after = request()
    const view = JSON.parse(readFileSync(file))
    assert.equal(view.notes,'carry')
    assert.deepEqual(view.exclude,status==='failed' ? ['msg_early'] : [])
    if (status==='failed') assert.deepEqual(after.messages,accepted.messages)
  }
  console.log('late prune, reject/retry, rollback, acceptance, failed and successful checkpoint: ok')
} finally { rmSync(root,{recursive:true,force:true}) }
