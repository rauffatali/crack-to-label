const assert = require('node:assert/strict')
const { EventEmitter } = require('node:events')
const fs = require('node:fs')
const path = require('node:path')
const test = require('node:test')
const vm = require('node:vm')

const source = fs.readFileSync(path.join(__dirname, 'main.cjs'), 'utf8')
const preload = fs.readFileSync(path.join(__dirname, 'preload.cjs'), 'utf8')

async function launcher(overrides = {}, options = {}) {
  const env = { ...overrides }
  const calls = { probes: [], closedProbes: 0, spawns: [], gets: [], windows: [],
    loads: [], errors: [], console: [], kills: [], bridges: [], timers: [], contents: [], external: [],
    appIds: [], dockIcons: [] }
  const app = new EventEmitter()
  app.setAppUserModelId = (id) => calls.appIds.push(id)
  app.dock = { setIcon: (icon) => calls.dockIcons.push(icon) }
  let ready
  app.whenReady = () => ({ then(fn) { ready = Promise.resolve().then(fn); return ready } })
  app.quit = () => { calls.quit = true; app.emit('before-quit') }
  class BrowserWindow {
    constructor(settings) {
      calls.windows.push(settings)
      this.webContents = new EventEmitter()
      this.webContents.getURL = () => this.currentUrl || ''
      this.webContents.setWindowOpenHandler = (handler) => { this.webContents.open = handler }
      calls.contents.push(this.webContents)
    }
    loadURL(url) {
      assert.equal(this.webContents.listenerCount('will-navigate'), 1)
      assert.equal(this.webContents.listenerCount('will-redirect'), 1)
      assert.equal(typeof this.webContents.open, 'function')
      this.currentUrl = url
      calls.loads.push(url)
      if (options.redirect) {
        const event = { url: options.redirect, isMainFrame: true,
          preventDefault() { calls.redirectBlocked = true } }
        this.webContents.emit('will-redirect', event)
        if (!calls.redirectBlocked) this.currentUrl = options.redirect
      }
      vm.runInNewContext(preload, {
        process: { env },
        require: () => ({
          contextBridge: { exposeInMainWorld: (name, value) => calls.bridges.push({ name, value }) },
          ipcRenderer: { invoke() { throw new Error('unexpected fixture IPC invocation') } },
        }),
      })
    }
    static getAllWindows() { return [] }
  }
  const net = {
    createServer() {
      const server = new EventEmitter()
      server.unref = () => server
      server.listen = (binding, fn) => {
        calls.probes.push(binding)
        queueMicrotask(() => {
          if (options.probeError) server.emit('error', Object.assign(new Error('fixture port busy'), { code: 'EADDRINUSE' }))
          else fn()
        })
      }
      server.close = (fn) => { calls.closedProbes++; fn() }
      return server
    },
  }
  const http = {
    get(url, fn) {
      calls.gets.push(url)
      if (options.httpError) throw new Error('fixture health failure')
      const request = new EventEmitter()
      request.setTimeout = () => request
      request.destroy = () => {}
      queueMicrotask(() => fn({ statusCode: 200, resume() {} }))
      return request
    },
  }
  const children = {
    spawn(command, args, settings) {
      if (!Array.isArray(args)) {
        settings = args
        args = []
      }
      const child = new EventEmitter()
      Object.assign(child, { pid: 100 + calls.spawns.length, exitCode: null, signalCode: null,
        stdout: new EventEmitter(), stderr: new EventEmitter() })
      child.kill = (sig) => calls.kills.push([child.pid, sig])
      calls.spawns.push({ command, args, settings, child })
      return child
    },
    spawnSync: (command, args) => calls.kills.push([command, args]),
  }
  const modules = {
    path, url: require('node:url'), http, net, fs: { existsSync: () => false },
    child_process: children,
    electron: { app, BrowserWindow, ipcMain: { handle() {} },
      shell: { openExternal(url) {
        calls.external.push(url)
        return options.externalError ? Promise.reject(new Error('fixture external failure')) : Promise.resolve()
      } },
      dialog: { showErrorBox: (title, message) => calls.errors.push({ title, message }) } },
  }
  vm.runInNewContext(source, {
    __dirname, Buffer,
    Date: { now: () => options.now ? options.now() : Date.now() },
    process: { env, platform: options.platform || 'win32', kill: (...args) => calls.kills.push(args) },
    require(name) { assert.ok(Object.hasOwn(modules, name), `unexpected module ${name}`); return modules[name] },
    console: { error: (value) => calls.console.push(String(value)), log() {} },
    setTimeout: (...args) => calls.timers.push(args),
  }, { filename: 'main.cjs' })
  await ready
  return { calls, app }
}

function rejected(calls, variable, raw) {
  assert.equal(calls.errors.length, 1)
  assert.ok(calls.errors[0].message.startsWith(variable))
  assert.equal(calls.quit, true)
  for (const key of ['probes', 'spawns', 'gets', 'windows', 'loads', 'bridges', 'kills', 'timers']) {
    assert.equal(calls[key].length, 0, `${key} reached on rejection`)
  }
  assert.equal(calls.closedProbes, 0)
  if (raw.includes('fixture-secret')) {
    assert.ok(!JSON.stringify(calls.errors).includes('fixture-secret'))
    assert.ok(!JSON.stringify(calls.console).includes('fixture-secret'))
  }
}

test('default startup probes and spawns loopback, preserves renderer security and cleanup', async () => {
  const { calls, app } = await launcher()
  assert.equal(calls.errors.length, 0)
  assert.equal(calls.probes[0].host, '127.0.0.1')
  assert.equal(calls.probes[0].port, 7878)
  assert.equal(calls.probes[0].exclusive, true)
  assert.equal(calls.closedProbes, 1)
  assert.deepEqual(Array.from(calls.spawns[0].args), ['-m', 'uvicorn', 'gui.backend.main:app', '--host', '127.0.0.1', '--port', '7878'])
  assert.equal(calls.spawns.length, 2)
  assert.equal(calls.spawns[0].settings.cwd, path.resolve(__dirname, '..', '..', '..'))
  assert.equal(calls.spawns[1].settings.cwd, path.resolve(__dirname, '..'))
  assert.deepEqual(calls.gets, ['http://127.0.0.1:7878/api/health', 'http://127.0.0.1:5173'])
  assert.deepEqual(calls.loads, ['http://127.0.0.1:5173'])
  assert.equal(calls.bridges[0].value.apiBase, 'http://127.0.0.1:7878/api')
  assert.deepEqual(calls.appIds, ['CrackToLabel.Desktop'])
  assert.equal(calls.windows[0].icon, path.resolve(__dirname, '../public/assets/branding/crack-to-label-icon.ico'))
  assert.ok(fs.existsSync(calls.windows[0].icon))
  assert.equal(calls.windows[0].webPreferences.contextIsolation, true)
  assert.equal(calls.windows[0].webPreferences.nodeIntegration, false)
  app.emit('activate')
  assert.equal(calls.loads.length, 2)
  app.emit('before-quit')
  assert.equal(calls.kills.length, 2)
  assert.deepEqual(calls.kills.map(x => x[1][1]), ['101', '100'])
})

test('macOS startup uses the approved PNG as the Dock icon', async () => {
  const { calls } = await launcher({}, { platform: 'darwin' })
  const icon = path.resolve(__dirname, '../public/assets/branding/crack-to-label-icon.png')
  assert.deepEqual(calls.dockIcons, [icon])
  assert.deepEqual(calls.appIds, [])
  assert.ok(fs.existsSync(icon))
})

test('explicit IPv6 bind stays unbracketed while health and renderer URLs are bracketed', async () => {
  const { calls } = await launcher({ CTL_BACKEND_HOST: '::1', CTL_BACKEND_PORT: '7890',
    CTL_DESKTOP_URL: 'http://[::1]:5173', CTL_API_BASE: 'http://[::1]:7890/api' })
  assert.equal(calls.errors.length, 0)
  assert.equal(calls.probes[0].host, '::1')
  assert.equal(calls.spawns[0].args[4], '::1')
  assert.equal(calls.spawns[0].args[6], '7890')
  assert.equal(calls.spawns.length, 1)
  assert.deepEqual(calls.gets, ['http://[::1]:7890/api/health', 'http://[::1]:5173'])
  assert.equal(calls.bridges[0].value.apiBase, 'http://[::1]:7890/api')
})

test('canonical explicit loopback hosts accept both port boundaries', async (t) => {
  for (const host of ['127.0.0.1', '::1']) {
    for (const port of ['1', '65535']) {
      await t.test(`${host} port=${port}`, async () => {
        const urlHost = host === '::1' ? '[::1]' : host
        const { calls } = await launcher({ CTL_BACKEND_HOST: host, CTL_BACKEND_PORT: port,
          CTL_API_BASE: `http://${urlHost}:${port}/api`, CTL_SKIP_FRONTEND: '1' })
        assert.equal(calls.errors.length, 0)
        assert.equal(calls.probes[0].host, host)
        assert.equal(calls.probes[0].port, Number(port))
        assert.equal(calls.spawns[0].args[4], host)
        assert.equal(calls.spawns[0].args[6], port)
        assert.equal(calls.gets[0], `http://${urlHost}:${port}/api/health`)
      })
    }
  }
})

test('external local backend is connected without probe or spawn; API injection remains authoritative', async () => {
  const { calls } = await launcher({ CTL_SKIP_BACKEND: '1', CTL_SKIP_FRONTEND: '1',
    CTL_BACKEND_PORT: '7891', CTL_DESKTOP_URL: 'http://127.0.0.1:5173/',
    CTL_API_BASE: 'https://[::1]:7891/api', VITE_API_BASE: 'https://fixture-secret.example/api' })
  assert.equal(calls.errors.length, 0)
  assert.equal(calls.probes.length, 0)
  assert.equal(calls.spawns.length, 0)
  assert.equal(calls.gets[0], 'http://127.0.0.1:7891/api/health')
  assert.equal(calls.bridges[0].value.apiBase, 'https://[::1]:7891/api')
})

test('POSIX managed startup retains detached process-group cleanup', async () => {
  const { calls, app } = await launcher({}, { platform: 'linux' })
  assert.equal(calls.errors.length, 0)
  assert.ok(calls.spawns.every(x => x.settings.detached))
  app.emit('before-quit')
  assert.deepEqual(calls.kills, [[-101, 'SIGTERM'], [-100, 'SIGTERM']])
})

test('port conflict fails before children, connections or renderer creation', async () => {
  const { calls } = await launcher({}, { probeError: true })
  assert.equal(calls.errors.length, 1)
  assert.equal(calls.spawns.length, 0)
  assert.equal(calls.gets.length, 0)
  assert.equal(calls.windows.length, 0)
})

test('health failure quits and cleans both managed fixture children', async () => {
  const { calls } = await launcher({}, { httpError: true })
  assert.equal(calls.errors.length, 1)
  assert.equal(calls.quit, true)
  assert.equal(calls.closedProbes, 1)
  assert.equal(calls.windows.length, 0)
  assert.equal(calls.kills.length, 2)
})

test('noncanonical backend hosts are rejected before all side effects in managed and skip modes', async (t) => {
  const hosts = ['', ' ', '127.0.0.1 ', '\t127.0.0.1', 'localhost', 'LOCALHOST', '0.0.0.0', '::',
    '192.168.1.10', '8.8.8.8', '169.254.0.1', 'fe80::1', 'fixture-secret.example', '127.1',
    '2130706433', '0177.0.0.1', '0x7f000001', '[::1]', '::ffff:127.0.0.1', '::1%lo0',
    '[::1%lo0]', 'http://127.0.0.1', '127.0.0.1:7878', '\0', '127.000.0.1']
  for (const host of hosts) {
    for (const skip of [false, true]) {
      await t.test(`${JSON.stringify(host)} skip=${skip}`, async () => {
        const { calls } = await launcher({ CTL_BACKEND_HOST: host,
          ...(skip ? { CTL_SKIP_BACKEND: '1', CTL_SKIP_FRONTEND: '1' } : {}) })
        rejected(calls, 'CTL_BACKEND_HOST', host)
      })
    }
  }
})

test('invalid backend ports cannot silently select another bind', async (t) => {
  for (const port of ['', ' ', '0', '-1', '65536', '1.5', '1e3', '07878', '+80', '0x50', '80\n']) {
    await t.test(JSON.stringify(port), async () => {
      const { calls } = await launcher({ CTL_BACKEND_PORT: port })
      rejected(calls, 'CTL_BACKEND_PORT', port)
    })
  }
})

test('URL overrides reject remote and ambiguous authorities even with both services external', async (t) => {
  const urls = ['', ' ', 'http://localhost/api', 'http://fixture-secret.example/api',
    'http://0.0.0.0/api', 'http://[::]/api', 'http://192.168.1.10/api', 'http://8.8.8.8/api',
    'http://169.254.0.1/api', 'http://127.1/api', 'http://0x7f000001/api', 'http://2130706433/api',
    'http://[::ffff:127.0.0.1]/api', 'http://[::1%lo0]/api', 'http://[::1',
    'http://fixture-secret@127.0.0.1/api', 'http://127.0.0.1@fixture-secret.example/api',
    'http://127.0.0.1.fixture-secret.example/api', 'http://127.0.0.1:65536/api',
    'http://127.0.0.1:07878/api', 'http://127.0.0.1\\@fixture-secret.example/api',
    'http://127.0.0.1/api\n', 'http://127.0.0.1 api', 'file:///api', 'javascript:alert(1)',
    '//127.0.0.1/api', 'HTTP://127.0.0.1/api']
  for (const variable of ['CTL_DESKTOP_URL', 'CTL_API_BASE']) {
    for (const url of urls) {
      await t.test(`${variable} ${JSON.stringify(url)}`, async () => {
        const { calls } = await launcher({ CTL_SKIP_BACKEND: '1', CTL_SKIP_FRONTEND: '1', [variable]: url })
        rejected(calls, variable, url)
      })
    }
  }
})

test('frontend HTTPS is rejected because its readiness client supports HTTP only', async () => {
  const { calls } = await launcher({ CTL_DESKTOP_URL: 'https://127.0.0.1:5173' })
  rejected(calls, 'CTL_DESKTOP_URL', '')
})

function navigate(contents, eventName, url, isMainFrame = true) {
  let prevented = false
  contents.emit(eventName, { url, isMainFrame, preventDefault() { prevented = true } })
  return prevented
}

function openLink(contents, url, extra = {}) {
  return contents.open({ url, disposition: 'foreground-tab', ...extra })
}

test('same-origin routes, fragments and reload targets stay inside the configured origin', async (t) => {
  for (const base of ['http://127.0.0.1:5173', 'http://[::1]:7890']) {
    const { calls } = await launcher({ CTL_DESKTOP_URL: base })
    for (const suffix of ['', '/route?fixture=1#section', '/#section']) {
      for (const event of ['will-navigate', 'will-redirect']) {
        await t.test(`${base}${suffix} ${event}`, () => {
          assert.equal(navigate(calls.contents[0], event, base + suffix), false)
        })
      }
    }
    assert.equal(calls.external.length, 0)
  }
})

test('navigation and redirects deny remote, different local origins and unsafe schemes', async (t) => {
  const { calls } = await launcher()
  const targets = ['https://example.com/docs', 'http://127.0.0.1:5174', 'https://127.0.0.1:5173',
    'http://[::1]:5173', 'http://localhost:5173', 'http://127.1:5173',
    'http://user@127.0.0.1:5173', 'file:///fixture', 'javascript:alert(1)',
    '//example.com', 'http://127.0.0.1:5173\\@example.com']
  for (const target of targets) {
    for (const event of ['will-navigate', 'will-redirect']) {
      await t.test(`${event} ${target}`, () => {
        assert.equal(navigate(calls.contents[0], event, target), true)
      })
    }
  }
  assert.equal(calls.external.length, 0)
  assert.equal(calls.windows.length, 1)
})

test('initial local-to-remote HTTP redirect is stopped before commit without browser dispatch', async () => {
  const { calls } = await launcher({}, { redirect: 'https://example.com/redirect' })
  assert.equal(calls.redirectBlocked, true)
  assert.equal(calls.contents[0].getURL(), 'http://127.0.0.1:5173')
  assert.equal(calls.external.length, 0)
})

test('user documentation links open once in the system browser and never create Electron windows', async () => {
  const { calls } = await launcher()
  const contents = calls.contents[0]
  contents.emit('input-event', {}, { type: 'mouseUp' })
  assert.equal(openLink(contents, 'https://huggingface.co/docs').action, 'deny')
  assert.deepEqual(calls.external, ['https://huggingface.co/docs'])
  assert.equal(openLink(contents, 'https://huggingface.co/docs').action, 'deny')
  assert.equal(calls.external.length, 1)
  assert.equal(calls.windows.length, 1)
})

test('keyboard and touch activation can open validated documentation links', async () => {
  const { calls } = await launcher()
  const contents = calls.contents[0]
  contents.emit('before-input-event', {}, { type: 'keyDown', key: 'Enter' })
  assert.equal(openLink(contents, 'https://example.com/keyboard').action, 'deny')
  contents.emit('input-event', {}, { type: 'gestureTap' })
  assert.equal(openLink(contents, 'http://example.com/touch').action, 'deny')
  assert.deepEqual(calls.external, ['https://example.com/keyboard', 'http://example.com/touch'])
})

test('automatic popups, unsafe destinations, forms and same-origin popups never dispatch', async (t) => {
  const { calls } = await launcher()
  const contents = calls.contents[0]
  assert.equal(openLink(contents, 'https://example.com/automatic').action, 'deny')
  const targets = ['file:///fixture', 'javascript:alert(1)', 'mailto:fixture@example.com',
    '//example.com', 'https:///example.com', 'https://user:secret@example.com',
    'https://@example.com', 'https://example.com\\evil', 'https://example.com/\n',
    'https://%65xample.com', 'http://127.1', 'http://127.0.0.1:5173/local']
  for (const target of targets) {
    await t.test(target, () => {
      contents.emit('input-event', {}, { type: 'mouseUp' })
      assert.equal(openLink(contents, target).action, 'deny')
      assert.equal(calls.external.length, 0)
    })
  }
  for (const extra of [{ disposition: 'other' }, { disposition: 'default' }, { postBody: { data: [] } }]) {
    contents.emit('input-event', {}, { type: 'mouseUp' })
    assert.equal(openLink(contents, 'https://example.com', extra).action, 'deny')
  }
  assert.equal(calls.external.length, 0)
  assert.equal(calls.windows.length, 1)
})

test('expired input, navigation and renderer loss invalidate pending external activation', async () => {
  let now = 1000
  const { calls } = await launcher({}, { now: () => now })
  const contents = calls.contents[0]
  contents.emit('input-event', {}, { type: 'mouseUp' })
  now = 2001
  openLink(contents, 'https://example.com/expired')
  for (const event of ['will-navigate', 'will-redirect']) {
    contents.emit('input-event', {}, { type: 'mouseUp' })
    assert.equal(navigate(contents, event, 'https://example.com/remote'), true)
    openLink(contents, 'https://example.com/after-navigation')
  }
  contents.emit('input-event', {}, { type: 'mouseUp' })
  contents.emit('render-process-gone')
  openLink(contents, 'https://example.com/after-renderer-loss')
  assert.equal(calls.external.length, 0)
})

test('external browser rejection is handled with a fixed error message', async () => {
  const { calls } = await launcher({}, { externalError: true })
  calls.contents[0].emit('input-event', {}, { type: 'mouseUp' })
  assert.equal(openLink(calls.contents[0], 'https://example.com/docs').action, 'deny')
  await Promise.resolve()
  assert.equal(calls.external.length, 1)
  assert.equal(calls.errors.at(-1).message, 'Open this documentation link in your browser.')
})
