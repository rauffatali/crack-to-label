const assert = require('node:assert/strict')
const fs = require('node:fs')
const http = require('node:http')
const os = require('node:os')
const path = require('node:path')
const test = require('node:test')

const serverLifecycle = require('./playwright-server.cjs')
const {
  assertOwnedProcess,
  createLifecycle,
  frontendRoot,
  listeners,
  logPaths,
  processInfo,
  reconcileStaleState,
  resolveViteEntrypoint,
} = serverLifecycle._internals

async function freePort() {
  const server = http.createServer()
  await new Promise((resolve, reject) => {
    server.once('error', reject)
    server.listen(0, '127.0.0.1', resolve)
  })
  const address = server.address()
  await new Promise((resolve) => server.close(resolve))
  return address.port
}

function fixture(name, source) {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), `playwright-server-${name}-`))
  const script = path.join(root, `${name}.cjs`)
  fs.writeFileSync(script, source, 'utf8')
  return { root, script, stateFile: path.join(root, 'ownership.json') }
}

test('resolves application-owned Vite from the frontend working directory', () => {
  const vite = resolveViteEntrypoint()
  assert.equal(frontendRoot, path.resolve(__dirname, '..'))
  assert.ok(vite.startsWith(fs.realpathSync(path.join(frontendRoot, 'node_modules'))))
  assert.equal(path.basename(vite), 'vite.js')
})

test('early child exit reports bounded stderr and removes lifecycle files', async () => {
  const files = fixture(
    'early-exit',
    "process.stderr.write('EARLY_EXIT_MARKER\\n'); process.exit(7)\n",
  )
  try {
    const lifecycle = createLifecycle({
      port: await freePort(),
      viteCli: files.script,
      stateFile: files.stateFile,
      readinessTimeoutMs: 2_000,
    })
    await assert.rejects(
      lifecycle.setup(),
      (error) => {
        assert.match(
          error.message,
          /Vite exited before (?:its process identity was recorded|HTTP readiness)/,
        )
        assert.match(error.message, /EARLY_EXIT_MARKER/)
        assert.match(error.message, /child exit code: 7/)
        return true
      },
    )
    assert.equal(fs.existsSync(files.stateFile), false)
    assert.equal(fs.existsSync(logPaths(files.stateFile).stdout), false)
    assert.equal(fs.existsSync(logPaths(files.stateFile).stderr), false)
  } finally {
    fs.rmSync(files.root, { recursive: true, force: true })
  }
})

test('readiness timeout terminates the spawned child and clears ownership', async () => {
  const files = fixture('timeout', '')
  const pidFile = path.join(files.root, 'child.pid')
  fs.writeFileSync(
    files.script,
    `require('fs').writeFileSync(${JSON.stringify(pidFile)}, String(process.pid));`
      + 'setInterval(() => {}, 1000)\n',
    'utf8',
  )
  const port = await freePort()
  try {
    const lifecycle = createLifecycle({
      port,
      viteCli: files.script,
      stateFile: files.stateFile,
      readinessTimeoutMs: 750,
    })
    await assert.rejects(lifecycle.setup(), /Vite did not reach HTTP readiness/)
    const pid = Number(fs.readFileSync(pidFile, 'utf8'))
    assert.equal(processInfo(pid).running, false)
    assert.deepEqual(listeners(port), [])
    assert.equal(fs.existsSync(files.stateFile), false)
  } finally {
    fs.rmSync(files.root, { recursive: true, force: true })
  }
})

test('port conflict reports listener ownership and does not stop it', async () => {
  const server = http.createServer((_request, response) => response.end('occupied'))
  await new Promise((resolve, reject) => {
    server.once('error', reject)
    server.listen(0, '127.0.0.1', resolve)
  })
  const port = server.address().port
  const files = fixture('conflict', 'setInterval(() => {}, 1000)\n')
  try {
    const lifecycle = createLifecycle({
      port,
      viteCli: files.script,
      stateFile: files.stateFile,
      readinessTimeoutMs: 1_000,
    })
    await assert.rejects(lifecycle.setup(), /Port .* is already in use/)
    assert.equal(server.listening, true)
  } finally {
    await new Promise((resolve) => server.close(resolve))
    fs.rmSync(files.root, { recursive: true, force: true })
  }
})

test('stale state is removed and PID identity mismatch is never terminated', async () => {
  const files = fixture('stale', '')
  try {
    fs.writeFileSync(files.stateFile, '{"pid":"incomplete"}\n', 'utf8')
    await reconcileStaleState(files.stateFile)
    assert.equal(fs.existsSync(files.stateFile), false)

    const current = processInfo(process.pid)
    assert.throws(
      () => assertOwnedProcess({
        pid: process.pid,
        startIdentity: `${current.startIdentity}-reused`,
        executable: process.execPath,
        port: awaitFreePortPlaceholder,
      }),
      /process identity changed/,
    )
    assert.equal(processInfo(process.pid).running, true)
  } finally {
    fs.rmSync(files.root, { recursive: true, force: true })
  }
})

// A stable non-listening port is sufficient because identity mismatch is
// rejected before any termination decision.
const awaitFreePortPlaceholder = 49_999
