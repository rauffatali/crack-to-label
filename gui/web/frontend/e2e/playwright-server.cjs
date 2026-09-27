const { spawn, spawnSync } = require('child_process')
const crypto = require('crypto')
const fs = require('fs')
const http = require('http')
const os = require('os')
const path = require('path')

const frontendRoot = path.resolve(__dirname, '..')
const stateEnvironmentKey = 'CRACK_TO_LABEL_PLAYWRIGHT_VITE_STATE_FILE'
const defaultHost = '127.0.0.1'
const defaultPort = 5173
const outputLineLimit = 20
const outputCharacterLimit = 8_000
const processHelper = path.join(__dirname, 'playwright-process.ps1')

function debugStage(stage, details = {}) {
  if (process.env.CRACK_TO_LABEL_PLAYWRIGHT_SERVER_DEBUG !== '1') return
  const safeDetails = JSON.stringify(details).slice(0, 2_000)
  const line = `[playwright-vite] ${stage} ${safeDetails}\n`
  const debugFile = process.env.CRACK_TO_LABEL_PLAYWRIGHT_SERVER_DEBUG_FILE
  if (debugFile) {
    fs.appendFileSync(debugFile, line)
  } else {
    process.stderr.write(line)
  }
}

function resolveViteEntrypoint(root = frontendRoot) {
  const packagePath = require.resolve('vite/package.json', { paths: [root] })
  const entrypoint = fs.realpathSync(path.join(path.dirname(packagePath), 'bin', 'vite.js'))
  const ownedModulesRoot = fs.realpathSync(path.join(root, 'node_modules')) + path.sep
  if (!entrypoint.startsWith(ownedModulesRoot)) {
    throw new Error(`Resolved Vite entrypoint is not application-owned: ${entrypoint}`)
  }
  return entrypoint
}

function defaultStateFile(root = frontendRoot) {
  const identity = crypto.createHash('sha256').update(root).digest('hex').slice(0, 16)
  return path.join(os.tmpdir(), `crack-to-label-playwright-vite-${identity}.json`)
}

function logPaths(stateFile) {
  return {
    stdout: `${stateFile}.stdout.log`,
    stderr: `${stateFile}.stderr.log`,
  }
}

function removeFile(file) {
  try {
    fs.rmSync(file, { force: true })
  } catch (error) {
    if (error.code !== 'ENOENT') throw error
  }
}

function removeLifecycleFiles(stateFile) {
  const logs = logPaths(stateFile)
  removeFile(stateFile)
  removeFile(logs.stdout)
  removeFile(logs.stderr)
}

function readState(stateFile) {
  try {
    return { exists: true, record: JSON.parse(fs.readFileSync(stateFile, 'utf8')) }
  } catch (error) {
    if (error.code === 'ENOENT') return { exists: false, record: null }
    return { exists: true, record: null, error: error.message }
  }
}

function writeState(stateFile, record) {
  fs.mkdirSync(path.dirname(stateFile), { recursive: true })
  const temporary = `${stateFile}.${process.pid}.tmp`
  fs.writeFileSync(temporary, `${JSON.stringify(record, null, 2)}\n`, { flag: 'wx' })
  fs.renameSync(temporary, stateFile)
}

function runProcessHelper(action, targetProcessId) {
  const result = spawnSync(
    'powershell.exe',
    [
      '-NoProfile',
      '-NonInteractive',
      '-ExecutionPolicy',
      'Bypass',
      '-File',
      processHelper,
      '-Action',
      action,
      '-TargetProcessId',
      String(Number(targetProcessId)),
    ],
    { encoding: 'utf8', windowsHide: true, timeout: 10_000 },
  )
  if (result.error) throw result.error
  if (result.status !== 0) {
    throw new Error(
      `Windows process inspection failed: ${result.stderr.trim() || `exit ${result.status}`}`,
    )
  }
  return result.stdout.trim()
}

function windowsProcessInfo(pid) {
  const output = runProcessHelper('identity', pid)
  if (output === 'missing') return { running: false }
  const separator = output.indexOf('|')
  if (separator < 1) throw new Error(`Unexpected process identity response: ${output}`)
  return {
    running: true,
    startIdentity: output.slice(0, separator),
    executable: output.slice(separator + 1),
  }
}

function posixProcessInfo(pid) {
  try {
    process.kill(pid, 0)
    let startIdentity
    if (process.platform === 'linux') {
      startIdentity = fs.readFileSync(`/proc/${pid}/stat`, 'utf8').trim().split(' ')[21]
    } else {
      const result = spawnSync(
        'ps',
        ['-o', 'lstart=', '-p', String(pid)],
        { encoding: 'utf8', timeout: 5_000 },
      )
      if (result.status !== 0 || !result.stdout.trim()) return { running: false }
      startIdentity = result.stdout.trim()
    }
    return { running: true, startIdentity, executable: process.execPath }
  } catch (error) {
    if (error.code === 'ESRCH' || error.code === 'ENOENT') return { running: false }
    throw error
  }
}

function processInfo(pid) {
  return process.platform === 'win32'
    ? windowsProcessInfo(pid)
    : posixProcessInfo(pid)
}

function windowsListeners(port) {
  // Get-NetTCPConnection can return no rows in restricted Windows sessions
  // even while the same process can connect to the listener. netstat reports
  // the kernel TCP table without that PowerShell provider dependency.
  const result = spawnSync(
    'netstat.exe',
    ['-ano', '-p', 'tcp'],
    { encoding: 'utf8', windowsHide: true, timeout: 5_000 },
  )
  if (result.error) throw result.error
  if (result.status !== 0) {
    throw new Error(
      `Listener inspection failed: ${result.stderr.trim() || `exit ${result.status}`}`,
    )
  }
  const expectedPort = Number(port)
  return result.stdout.split(/\r?\n/).flatMap((line) => {
    const fields = line.trim().split(/\s+/)
    if (
      fields.length < 5
      || fields[0].toUpperCase() !== 'TCP'
      || fields[3].toUpperCase() !== 'LISTENING'
    ) {
      return []
    }
    const local = fields[1]
    const separator = local.lastIndexOf(':')
    if (separator < 0 || Number(local.slice(separator + 1)) !== expectedPort) {
      return []
    }
    return [{
      address: local.slice(0, separator).replace(/^\[|\]$/g, ''),
      pid: Number(fields[4]),
    }]
  }).filter((listener) => Number.isInteger(listener.pid) && listener.pid > 0)
}

function posixListeners(port) {
  const result = spawnSync(
    'lsof',
    ['-nP', `-iTCP:${Number(port)}`, '-sTCP:LISTEN', '-t'],
    { encoding: 'utf8', timeout: 5_000 },
  )
  if (result.error && result.error.code === 'ENOENT') {
    throw new Error('Listener ownership requires lsof on this platform.')
  }
  if (result.status !== 0 && result.status !== 1) {
    throw new Error(`Listener inspection failed: ${result.stderr.trim() || `exit ${result.status}`}`)
  }
  return result.stdout.trim().split(/\r?\n/).filter(Boolean).map((pid) => ({
    address: '*',
    pid: Number(pid),
  }))
}

function listeners(port) {
  return process.platform === 'win32'
    ? windowsListeners(port)
    : posixListeners(port)
}

function sameExecutable(actual, expected) {
  if (!actual || !expected) return false
  const normalize = process.platform === 'win32'
    ? (value) => path.resolve(value).toLowerCase()
    : (value) => path.resolve(value)
  return normalize(actual) === normalize(expected)
}

function ownership(record) {
  const info = processInfo(record.pid)
  const portListeners = listeners(record.port)
  return {
    running: info.running,
    identityMatches: info.running && info.startIdentity === record.startIdentity,
    executableMatches: info.running && sameExecutable(info.executable, record.executable),
    process: info,
    listeners: portListeners,
    listenerOwned: portListeners.length > 0
      && portListeners.every((listener) => listener.pid === record.pid),
  }
}

function isValidRecord(record) {
  return Boolean(
    record
    && Number.isInteger(record.pid)
    && record.pid > 0
    && typeof record.startIdentity === 'string'
    && record.startIdentity
    && typeof record.executable === 'string'
    && Number.isInteger(record.port),
  )
}

function assertOwnedProcess(record, { requireListener = false } = {}) {
  const state = ownership(record)
  if (!state.running) return { owned: false, state }
  if (!state.identityMatches || !state.executableMatches) {
    throw new Error('Refusing to manage a Playwright Vite PID whose process identity changed.')
  }
  if (state.listeners.length > 0 && !state.listenerOwned) {
    throw new Error(
      `Refusing to manage port ${record.port}; its listener is not the owned Vite process.`,
    )
  }
  if (requireListener && !state.listenerOwned) {
    throw new Error(`Owned Vite process ${record.pid} is not listening on port ${record.port}.`)
  }
  return { owned: true, state }
}

function stopProcessTree(pid) {
  if (process.platform === 'win32') {
    // taskkill can be denied in managed Windows sessions even for a process
    // created by this test runner. Terminating the verified Vite parent through
    // Node closes its esbuild service pipe; bounded post-stop checks prove the
    // listener and child service both disappear.
    try {
      process.kill(pid, 'SIGTERM')
    } catch (error) {
      if (error.code !== 'ESRCH') throw error
    }
    return
  }
  try {
    process.kill(-pid, 'SIGTERM')
  } catch (error) {
    if (error.code !== 'ESRCH') throw error
  }
}

function delay(milliseconds) {
  return new Promise((resolve) => setTimeout(resolve, milliseconds))
}

function reachable(url, requestTimeoutMs = 750) {
  return new Promise((resolve) => {
    let settled = false
    const finish = (result) => {
      if (settled) return
      settled = true
      resolve(result)
    }
    const request = http.get(url, (response) => {
      response.resume()
      finish(response.statusCode >= 200 && response.statusCode < 500)
    })
    request.setTimeout(requestTimeoutMs, () => {
      request.destroy()
      finish(false)
    })
    request.on('error', () => finish(false))
  })
}

async function waitForNoProcessOrListener(record, timeoutMs) {
  const deadline = Date.now() + timeoutMs
  do {
    const info = processInfo(record.pid)
    const portListeners = listeners(record.port)
    if (!info.running && portListeners.length === 0) return
    await delay(100)
  } while (Date.now() < deadline)
  throw new Error(
    `Timed out after ${timeoutMs} ms waiting for Vite PID ${record.pid} `
    + `and port ${record.port} to stop.`,
  )
}

function boundedOutput(file) {
  try {
    const text = fs.readFileSync(file, 'utf8')
    const lines = text.split(/\r?\n/).filter(Boolean).slice(-outputLineLimit)
    return lines.join('\n').slice(-outputCharacterLimit)
  } catch (error) {
    return error.code === 'ENOENT' ? '' : `<unavailable: ${error.message}>`
  }
}

function describeState(stateFile) {
  const state = readState(stateFile)
  if (!state.exists) return 'absent'
  if (!state.record) return `invalid (${state.error})`
  return JSON.stringify({
    pid: state.record.pid,
    startIdentity: state.record.startIdentity,
    port: state.record.port,
  })
}

function startupFailure(message, context) {
  const portState = listeners(context.port)
  const lines = [
    message,
    `resolved executable: ${context.executable}`,
    `argv: ${JSON.stringify(context.argv)}`,
    `working directory: ${context.cwd}`,
    `child PID: ${context.pid || 'not created'}`,
    `child exit code: ${context.exitCode ?? 'not observed'}`,
    `child signal: ${context.signal ?? 'none'}`,
    `readiness timeout: ${context.readinessTimeoutMs} ms`,
    `port-listener state: ${portState.length ? JSON.stringify(portState) : 'none'}`,
    `ownership-file state: ${describeState(context.stateFile)}`,
    `last stdout lines:\n${boundedOutput(context.logs.stdout) || '<none>'}`,
    `last stderr lines:\n${boundedOutput(context.logs.stderr) || '<none>'}`,
  ]
  return new Error(lines.join('\n'))
}

async function cleanupOwnedRecord(record, stateFile) {
  let cleanupError
  try {
    debugStage('teardown.ownership.begin', { pid: record.pid })
    const current = assertOwnedProcess(record)
    debugStage('teardown.ownership.done', {
      pid: record.pid,
      owned: current.owned,
      listeners: current.state.listeners,
    })
    if (current.owned) {
      debugStage('teardown.stop.begin', { pid: record.pid })
      stopProcessTree(record.pid)
      await waitForNoProcessOrListener(record, 10_000)
      debugStage('teardown.stop.done', { pid: record.pid })
    } else {
      const portState = listeners(record.port)
      if (portState.length > 0) {
        throw new Error(
          `Port ${record.port} is owned by an unrelated process: ${JSON.stringify(portState)}`,
        )
      }
    }
  } catch (error) {
    cleanupError = error
  } finally {
    removeLifecycleFiles(stateFile)
  }
  if (cleanupError) throw cleanupError
}

async function cleanupSpawnedChild(child, port) {
  if (!child?.pid || child.exitCode !== null) return
  stopProcessTree(child.pid)
  const deadline = Date.now() + 10_000
  do {
    const info = processInfo(child.pid)
    const portListeners = listeners(port)
    if (!info.running && portListeners.length === 0) return
    await delay(100)
  } while (Date.now() < deadline)
  throw new Error(
    `Timed out waiting for newly spawned Vite PID ${child.pid} and port ${port} to stop.`,
  )
}

async function reconcileStaleState(stateFile) {
  const state = readState(stateFile)
  if (!state.exists) return
  if (!isValidRecord(state.record)) {
    removeLifecycleFiles(stateFile)
    return
  }
  try {
    const current = assertOwnedProcess(state.record)
    if (current.owned) {
      stopProcessTree(state.record.pid)
      await waitForNoProcessOrListener(state.record, 10_000)
    }
  } finally {
    removeLifecycleFiles(stateFile)
  }
}

function createLifecycle(overrides = {}) {
  const options = {
    host: defaultHost,
    port: defaultPort,
    cwd: frontendRoot,
    executable: process.execPath,
    viteCli: resolveViteEntrypoint(frontendRoot),
    readinessTimeoutMs: 30_000,
    stateFile: process.env[stateEnvironmentKey] || defaultStateFile(frontendRoot),
    ...overrides,
  }
  options.url = overrides.url || `http://${options.host}:${options.port}`
  options.logs = logPaths(options.stateFile)

  async function setup() {
    debugStage('setup.begin', { stateFile: options.stateFile, port: options.port })
    await reconcileStaleState(options.stateFile)
    debugStage('setup.reconciled')
    const occupied = listeners(options.port)
    const alreadyReachable = await reachable(options.url)
    debugStage('setup.preflight', { occupied, alreadyReachable })
    if (occupied.length > 0 || alreadyReachable) {
      throw startupFailure(`Port ${options.port} is already in use.`, {
        ...options,
        argv: [options.viteCli, '--host', options.host, '--port', String(options.port)],
      })
    }

    removeLifecycleFiles(options.stateFile)
    fs.mkdirSync(path.dirname(options.stateFile), { recursive: true })
    const stdoutFd = fs.openSync(options.logs.stdout, 'a')
    const stderrFd = fs.openSync(options.logs.stderr, 'a')
    const argv = [options.viteCli, '--host', options.host, '--port', String(options.port)]
    let child
    let terminal
    try {
      debugStage('setup.spawn.begin', {
        executable: options.executable,
        argv,
        cwd: options.cwd,
      })
      child = spawn(options.executable, argv, {
        cwd: options.cwd,
        detached: true,
        env: process.env,
        stdio: ['ignore', stdoutFd, stderrFd],
        windowsHide: true,
      })
      debugStage('setup.spawn.created', { pid: child.pid })
    } finally {
      fs.closeSync(stdoutFd)
      fs.closeSync(stderrFd)
    }
    child.once('error', (error) => {
      terminal = { error, exitCode: child.exitCode, signal: child.signalCode }
    })
    child.once('exit', (exitCode, signal) => {
      terminal = { exitCode, signal }
    })

    let record
    const context = {
      ...options,
      argv,
      pid: child.pid,
      exitCode: null,
      signal: null,
    }
    try {
      const identityDeadline = Date.now() + 2_000
      let info
      do {
        if (terminal) break
        if (child.pid) info = processInfo(child.pid)
        debugStage('setup.identity.poll', {
          pid: child.pid,
          running: Boolean(info?.running),
          terminal: terminal || null,
        })
        if (info?.running) break
        await delay(25)
      } while (Date.now() < identityDeadline)
      if (!info?.running) {
        const detail = terminal?.error ? `: ${terminal.error.message}` : '.'
        throw startupFailure(`Vite exited before its process identity was recorded${detail}`, {
          ...context,
          exitCode: terminal?.exitCode,
          signal: terminal?.signal,
        })
      }

      record = {
        version: 1,
        pid: child.pid,
        startIdentity: info.startIdentity,
        executable: options.executable,
        argv,
        cwd: options.cwd,
        host: options.host,
        port: options.port,
        url: options.url,
        createdAt: new Date().toISOString(),
      }
      debugStage('setup.state.write.begin', { pid: record.pid })
      writeState(options.stateFile, record)
      debugStage('setup.state.write.done', { stateFile: options.stateFile })
      process.env[stateEnvironmentKey] = options.stateFile
      child.unref()

      const deadline = Date.now() + options.readinessTimeoutMs
      while (Date.now() < deadline) {
        if (terminal) {
          throw startupFailure('Vite exited before HTTP readiness.', {
            ...context,
            exitCode: terminal.exitCode,
            signal: terminal.signal,
          })
        }
        if (await reachable(options.url)) {
          debugStage('setup.http.ready', { pid: record.pid })
          assertOwnedProcess(record, { requireListener: true })
          debugStage('setup.ownership.ready', { pid: record.pid })
          return record
        }
        await delay(100)
      }
      throw startupFailure('Vite did not reach HTTP readiness.', context)
    } catch (error) {
      debugStage('setup.failure', { message: error.message, pid: child?.pid })
      try {
        if (record) await cleanupOwnedRecord(record, options.stateFile)
        else {
          await cleanupSpawnedChild(child, options.port)
          removeLifecycleFiles(options.stateFile)
        }
      } catch (cleanupError) {
        error.message += `\nsetup-failure cleanup error: ${cleanupError.message}`
      }
      delete process.env[stateEnvironmentKey]
      throw error
    }
  }

  async function teardown() {
    debugStage('teardown.begin', { stateFile: options.stateFile })
    delete process.env[stateEnvironmentKey]
    const state = readState(options.stateFile)
    if (!state.exists) {
      removeLifecycleFiles(options.stateFile)
      debugStage('teardown.no_state')
      return
    }
    if (!isValidRecord(state.record)) {
      removeLifecycleFiles(options.stateFile)
      return
    }
    await cleanupOwnedRecord(state.record, options.stateFile)
    debugStage('teardown.done', { pid: state.record.pid })
  }

  return { setup, teardown, options }
}

const globalLifecycle = createLifecycle()

module.exports = globalLifecycle.setup
module.exports.teardown = globalLifecycle.teardown
module.exports._internals = {
  createLifecycle,
  defaultStateFile,
  frontendRoot,
  listeners,
  logPaths,
  ownership,
  processInfo,
  cleanupSpawnedChild,
  assertOwnedProcess,
  isValidRecord,
  reachable,
  reconcileStaleState,
  resolveViteEntrypoint,
}
