/**
 * Exercise the published DeepSeek Harness adapter against a running CKE
 * loopback server. This client supplies fixture results locally and never
 * runs tools requested by the model. It does not start the interactive agent.
 *
 * Install the pinned client packages in an isolated directory as shown in
 * docs/site/serving.html#deepseek-harness, then run with Node 24
 *   node --import tsx accept.mjs /absolute/path/to/bundle [--overload]
 *
 * CK_HARNESS_MODEL and CK_HARNESS_PORT select an existing service. Only use
 * --overload on an idle test instance since it fills the entire request queue.
 * Output includes local bundle hashes and per-turn events. A failed assertion
 * exits nonzero.
 */
import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { createReadStream, readFileSync } from 'node:fs'
import { join } from 'node:path'
import { PiAiAdapter } from '@deepseek-ai/dsh-llm-pi-ai'
import { resolveProfiles } from '@deepseek-ai/dsh-llm-pi-ai/src/config.ts'

const bundle = process.argv[2]
assert(bundle, 'Supply the compiled model directory used by the local server')
const { context_length: contextWindow } = JSON.parse(readFileSync(join(bundle, 'layout_decode.json'))).config
assert(Number.isSafeInteger(contextWindow) && contextWindow >= 8192,
  'This fixture requires 8192+ planned tokens. The pinned client reserves 4096 for context safety.')
const model = process.env.CK_HARNESS_MODEL ?? 'cke-local'
const port = Number(process.env.CK_HARNESS_PORT ?? 18418)
assert(Number.isInteger(port) && port >= 1 && port <= 65535, 'Invalid CKE loopback port')
const baseURL = `http://127.0.0.1:${port}/v1`
const response = await fetch(baseURL + '/models', { redirect: 'error', signal: AbortSignal.timeout(5000) })
assert(response.ok, 'CKE model discovery failed')
const advertised = (await response.json()).data.find(entry => entry.id === model)
assert(advertised, 'Model ID missing from the running CKE server')
assert.equal(advertised.cke_context_length, contextWindow, 'Server and local bundle context differ')
const profiles = resolveProfiles({ cke: {
  api: 'openai-completions', baseURL,
  compat: { maxTokensField: 'max_tokens', supportsDeveloperRole: false, supportsStore: false },
  models: [{ id: model, contextWindow, maxTokens: 160 }],
} })
const adapter = new PiAiAdapter({
  profiles: () => profiles, resolveApiKey: async () => 'local',
  auth: {
    credentials: { read: async () => undefined, list: async () => [] },
    authContext: { env: async () => undefined, fileExists: async () => false },
  },
})
// Discovery checks ID and capacity only. These hashes identify the supplied
// files locally and cannot establish which bytes the server actually loaded.
const hashes = {}
for (const file of ['libmodel.so','libckernel_engine.so','weights.bump','chat_template.jinja']) {
  const hash = createHash('sha256')
  for await (const bytes of createReadStream(join(bundle, file))) hash.update(bytes)
  hashes[file] = hash.digest('hex')
}
console.log(JSON.stringify({ model, contextWindow, hashes }))
const text = value => [{ type: 'text', text: value }]
const user = value => ({ role: 'user', content: text(value + ' /no_think') })
const tools = [{
  name: 'lookup_color', description: 'Look up a color code',
  parameters: { type: 'object', properties: { color: { type: 'string', enum: ['red','blue'] } },
    required: ['color'], additionalProperties: false },
}]

// Compare incremental text with completed blocks to catch missing or
// duplicated deltas even when the final answer looks correct.
async function turn(messages, functions) {
  const start = performance.now()
  const blocks = []
  let reason, usage, streamed = ''
  for await (const chunk of adapter.stream({
    provider: 'cke', model, messages, tools: functions, temperature: 0, maxTokens: 128,
    signal: AbortSignal.timeout(120000),
  })) {
    if (chunk.type === 'block-end') blocks.push(chunk.block)
    if (chunk.type === 'text-delta') streamed += chunk.text
    if (chunk.type === 'usage') usage = chunk.usage
    if (chunk.type === 'finish') reason = chunk.reason
  }
  const hash = createHash('sha256').update(JSON.stringify(blocks)).digest('hex')
  console.log(JSON.stringify({ reason, usage, ms: performance.now() - start, hash, blocks }))
  assert(['stop', 'tool-calls'].includes(reason?.kind))
  assert(usage.inputTokens > 0 && usage.outputTokens > 0)
  assert.equal(streamed, blocks.filter(b => b.type === 'text').map(b => b.text).join(''))
  return blocks
}

if (process.argv.includes('--overload')) {
  // Saturate one local flight and its eight waiting slots. Abort queued and
  // active streams on the first 429 before testing recovery.
  const cancel = new AbortController()
  let retryAfter
  const signal = AbortSignal.any([cancel.signal, AbortSignal.timeout(15000)])
  async function attempt() {
    try {
      const messages = [user('List the integers 1 to 250, one per line.')]
      for await (const event of adapter.stream({ provider:'cke', model, messages,
        temperature:0, maxTokens:128, signal })) {
        if (event.type === 'finish' && event.reason.failure?.status === 429) {
          retryAfter = event.reason.failure.providerRetryAfterMs
          cancel.abort()
        }
      }
    } catch (error) {
      if (!cancel.signal.aborted) throw error
    }
  }
  await Promise.all(Array.from({length:10}, attempt))
  assert(Number.isSafeInteger(retryAfter) && retryAfter > 0 && retryAfter <= 60000, 'expected retryable overload when all admission slots are busy')
  console.log('Observed HTTP 429. Waiting for Retry-After before recovery.')
  await new Promise(resolve => setTimeout(resolve, retryAfter))
}

const answer = await turn([user('What is the capital of France? Reply with the city only.')])
assert(answer.some(b => b.type === 'text' && /\bParis\b/i.test(b.text)))
// Start each color with fresh history. Keep call IDs across histories to
// catch reuse, and reveal the code only after validating the requested tool.
const seen = new Set()
for (const [color, code] of [['red','K482'], ['blue','N713']]) {
  const messages = [user('Call lookup_color once with color ' + color + '. After the tool responds, reply with only its code.')]
  const content = await turn(messages, tools)
  const calls = content.filter(b => b.type === 'tool-call')
  assert.equal(calls.length, 1)
  const [call] = calls
  assert.equal(call.name, 'lookup_color')
  assert.deepEqual(JSON.parse(call.arguments), { color })
  assert(call.id && !seen.has(call.id))
  seen.add(call.id)
  messages.push({ role: 'assistant', source: { kind: 'model', provider: 'cke', model }, content },
    { role: 'tool', source: { kind: 'tool', callId: call.id }, toolCallId: call.id,
      content: text(JSON.stringify({ code })) })
  const final = await turn(messages, tools)
  assert(!final.some(b => b.type === 'tool-call'))
  assert(final.some(b => b.type === 'text' && b.text.includes(code)))
}
