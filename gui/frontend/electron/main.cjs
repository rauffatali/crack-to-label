const path = require('path')
const http = require('http')
const net = require('net')
const fs = require('fs')
const { URL } = require('url')
const { spawn, spawnSync } = require('child_process')
const { app, BrowserWindow, ipcMain, dialog, shell } = require('electron')

class LocalConfigurationError extends Error {}

function localUrl(value, name, allowHttps = false) {
  const fail = () => {
    throw new LocalConfigurationError(
      `${name} must use ${allowHttps ? 'http or https' : 'http'} with literal 127.0.0.1 or [::1], without credentials.`,
    )
  }
  // Check the original authority before URL parsing can normalize numeric aliases.
  if (typeof value !== 'string' || /[\s\\\x00-\x1f\x7f]/.test(value)) fail()
  const authority = /^(https?):\/\/(127\.0\.0\.1|\[::1\])(?::([1-9][0-9]{0,4}))?(?=\/|$|[?#])/.exec(value)
  if (!authority || (!allowHttps && authority[1] !== 'http')) fail()
  if (authority[3] && Number(authority[3]) > 65535) fail()
  try {
    const parsed = new URL(value)
    if (parsed.username || parsed.password) fail()
  } catch {
    fail()
  }
  return value
}

function localConfiguration(env) {
  const backendHost = env.CTL_BACKEND_HOST === undefined ? '127.0.0.1' : env.CTL_BACKEND_HOST
  if (backendHost !== '127.0.0.1' && backendHost !== '::1') {
    throw new LocalConfigurationError('CTL_BACKEND_HOST must be exactly 127.0.0.1 or ::1.')
  }
  const port = env.CTL_BACKEND_PORT === undefined ? '7878' : env.CTL_BACKEND_PORT
  if (!/^[1-9][0-9]{0,4}$/.test(port) || Number(port) > 65535) {
    throw new LocalConfigurationError('CTL_BACKEND_PORT must be a decimal integer from 1 to 65535.')
  }
  const frontendUrl = localUrl(
    env.CTL_DESKTOP_URL === undefined ? 'http://127.0.0.1:5173' : env.CTL_DESKTOP_URL,
    'CTL_DESKTOP_URL',
  )
  localUrl(env.CTL_API_BASE === undefined ? 'http://127.0.0.1:7878/api' : env.CTL_API_BASE, 'CTL_API_BASE', true)
  const urlHost = backendHost === '::1' ? '[::1]' : backendHost
  return Object.freeze({
    backendHost,
    backendPort: Number(port),
    backendHealth: `http://${urlHost}:${port}/api/health`,
    frontendUrl,
    skipBackend: env.CTL_SKIP_BACKEND === '1',
    skipFrontend: env.CTL_SKIP_FRONTEND === '1' || env.CTL_DESKTOP_URL !== undefined,
  })
}

const frontendDir = path.resolve(__dirname, '..')
// frontendDir = <repo>/gui/frontend, so repo root is two levels up.
const repoRoot = path.resolve(frontendDir, '..', '..')
const brandingDir = path.join(frontendDir, 'public', 'assets', 'branding')
const pngIcon = path.join(brandingDir, 'crack-to-label-icon.png')

let backendProc = null
let frontendProc = null
let mainWindow = null

function killProcessTree(proc) {
  if (!proc || proc.exitCode !== null || proc.signalCode !== null) return

  const pid = proc.pid
  if (!pid) return

  if (process.platform === 'win32') {
    try {
      spawnSync('taskkill', ['/PID', String(pid), '/T', '/F'], {
        stdio: 'ignore',
        windowsHide: true,
      })
    } catch {}
    return
  }

  try {
    process.kill(-pid, 'SIGTERM')
  } catch {
    try {
      proc.kill('SIGTERM')
    } catch {}
  }
}

function stopManagedProcesses() {
  killProcessTree(frontendProc)
  killProcessTree(backendProc)
  frontendProc = null
  backendProc = null
}

function waitForHttp(url, timeoutMs = 60_000) {
  const started = Date.now()
  return new Promise((resolve, reject) => {
    const tick = () => {
      const req = http.get(url, (res) => {
        res.resume()
        if (res.statusCode && res.statusCode >= 200 && res.statusCode < 500) return resolve(true)
        retry()
      })
      req.on('error', retry)
      req.setTimeout(2000, () => {
        req.destroy(new Error('timeout'))
      })
    }
    const retry = () => {
      if (Date.now() - started > timeoutMs) return reject(new Error(`Timed out waiting for ${url}`))
      setTimeout(tick, 300)
    }
    tick()
  })
}

function assertPortAvailable(host, port) {
  return new Promise((resolve, reject) => {
    const server = net.createServer()
    server.unref()
    server.once('error', (err) => {
      if (err && err.code === 'EADDRINUSE') {
        reject(
          new Error(
            `Backend port ${host}:${port} is already in use. Close the previous app instance or set CTL_BACKEND_PORT.`,
          ),
        )
        return
      }
      reject(err)
    })
    server.listen({ host, port, exclusive: true }, () => {
      server.close(resolve)
    })
  })
}

function resolvePython() {
  if (process.env.CTL_PYTHON && String(process.env.CTL_PYTHON).trim()) {
    return String(process.env.CTL_PYTHON).trim()
  }
  // Prefer repo-local venv if present (common for local desktop usage).
  const venvPythonWin = path.join(repoRoot, '.venv', 'Scripts', 'python.exe')
  if (process.platform === 'win32' && fs.existsSync(venvPythonWin)) return venvPythonWin
  const venvPythonPosix = path.join(repoRoot, '.venv', 'bin', 'python')
  if (process.platform !== 'win32' && fs.existsSync(venvPythonPosix)) return venvPythonPosix
  return process.platform === 'win32' ? 'python' : 'python3'
}

async function startBackend(config) {
  if (config.skipBackend) return
  await assertPortAvailable(config.backendHost, config.backendPort)

  const python = resolvePython()
  const args = [
    '-m',
    'uvicorn',
    'gui.backend.main:app',
    '--host',
    config.backendHost,
    '--port',
    String(config.backendPort),
  ]
  const existingPyPath = process.env.PYTHONPATH || ''
  const mergedPyPath = existingPyPath
    ? `${repoRoot}${path.delimiter}${existingPyPath}`
    : repoRoot

  backendProc = spawn(python, args, {
    cwd: repoRoot,
    // Let uvicorn and Python tracebacks write directly to the terminal that
    // launched Electron. Piping through Electron can hide stderr on macOS.
    stdio: 'inherit',
    detached: process.platform !== 'win32',
    env: { ...process.env, PYTHONPATH: mergedPyPath },
  })
  backendProc.on('error', (err) => {
    console.error('[desktop] Failed to start backend:', err)
  })
}

function startFrontendDevServer(config) {
  if (config.skipFrontend) return
  // Start Vite dev server bound to localhost.
  // Use shell=true for Windows reliability (avoids spawn EINVAL for .cmd resolution).
  const cmd =
    process.platform === 'win32'
      ? 'npm run dev -- --host 127.0.0.1 --port 5173'
      : 'npm run dev -- --host 127.0.0.1 --port 5173'

  frontendProc = spawn(cmd, {
    cwd: frontendDir,
    stdio: 'pipe',
    detached: process.platform !== 'win32',
    env: { ...process.env },
    shell: true,
  })
  frontendProc.on('error', (err) => {
    console.error('[desktop] Failed to start frontend dev server:', err)
  })
  frontendProc.stdout.on('data', (d) => process.stdout.write(String(d)))
  frontendProc.stderr.on('data', (d) => process.stderr.write(String(d)))
}

function confineNavigation(contents, frontendUrl) {
  const origin = new URL(frontendUrl).origin
  const sameOrigin = (value) => {
    try {
      return new URL(localUrl(value, 'Navigation URL')).origin === origin
    } catch {
      return false
    }
  }
  let inputAt = null
  const confine = (event) => {
    inputAt = null
    if (!sameOrigin(event.url)) event.preventDefault()
  }
  contents.on('will-navigate', confine)
  contents.on('will-redirect', (event) => {
    if (event.isMainFrame) confine(event)
  })
  // Window-open details have no user-gesture flag; consume recent native input.
  contents.on('input-event', (_event, input) => {
    if (input.type === 'mouseUp' || input.type === 'gestureTap') inputAt = Date.now()
  })
  contents.on('before-input-event', (_event, input) => {
    if (input.type === 'keyDown' && (input.key === 'Enter' || input.key === ' ')) inputAt = Date.now()
  })
  contents.on('render-process-gone', () => { inputAt = null })
  contents.setWindowOpenHandler((details) => {
    const elapsed = inputAt === null ? Infinity : Date.now() - inputAt
    inputAt = null
    if (elapsed < 0 || elapsed > 1000 || !sameOrigin(contents.getURL()) || details.postBody ||
        !['foreground-tab', 'background-tab', 'new-window'].includes(details.disposition)) {
      return { action: 'deny' }
    }
    try {
      const value = details.url
      if (typeof value !== 'string' || /[\s\\\x00-\x1f\x7f]/.test(value) || !/^https?:\/\//.test(value)) {
        return { action: 'deny' }
      }
      const target = new URL(value)
      const authority = /^https?:\/\/([^/?#]+)/.exec(value)
      if (!authority || target.host !== authority[1] || target.username || target.password || target.origin === origin) {
        return { action: 'deny' }
      }
      void shell.openExternal(target.href).catch(() => {
        dialog.showErrorBox('Unable to open link', 'Open this documentation link in your browser.')
      })
    } catch {}
    return { action: 'deny' }
  })
}

/** Create the main desktop window that hosts the existing web UI. */
function createWindow(frontendUrl) {
  const win = new BrowserWindow({
    width: 1360,
    height: 800,
    icon: process.platform === 'win32' ? path.join(brandingDir, 'crack-to-label-icon.ico') : pngIcon,
    webPreferences: {
      preload: path.join(__dirname, 'preload.cjs'),
      contextIsolation: true,
      nodeIntegration: false,
    },
  })

  confineNavigation(win.webContents, frontendUrl)
  win.loadURL(frontendUrl)
  mainWindow = win
}

// Expose a folder picker to the renderer via IPC
ipcMain.handle('browse-dataset-folder', async () => {
  const result = await dialog.showOpenDialog({
    title: 'Select dataset folder',
    properties: ['openDirectory'],
  })
  if (result.canceled || !result.filePaths.length) return null
  return result.filePaths[0]
})

ipcMain.handle('browse-weights-file', async () => {
  const result = await dialog.showOpenDialog({
    title: 'Select custom weights (.pt / .pth)',
    properties: ['openFile'],
    filters: [
      { name: 'PyTorch weights', extensions: ['pt', 'pth'] },
      { name: 'All files', extensions: ['*'] },
    ],
  })
  if (result.canceled || !result.filePaths.length) return null
  return result.filePaths[0]
})

if (process.platform === 'win32') {
  app.setAppUserModelId('CrackToLabel.Desktop')
}

app.whenReady().then(async () => {
  let config
  try {
    config = localConfiguration(process.env)
    if (process.platform === 'darwin') app.dock.setIcon(pngIcon)
    await startBackend(config)
    startFrontendDevServer(config)

    // Wait for backend health + frontend availability before opening the window
    await Promise.all([waitForHttp(config.backendHealth, 90_000), waitForHttp(config.frontendUrl, 90_000)])
    createWindow(config.frontendUrl)
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err)
    console.error(err instanceof LocalConfigurationError ? message : err)
    dialog.showErrorBox('Crack-to-Label startup failed', message)
    app.quit()
    return
  }

  app.on('activate', () => {
    if (BrowserWindow.getAllWindows().length === 0) createWindow(config.frontendUrl)
  })
})

app.on('window-all-closed', () => {
  if (process.platform !== 'darwin') {
    app.quit()
  }
})

app.on('before-quit', () => {
  stopManagedProcesses()
})

