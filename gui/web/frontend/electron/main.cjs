const path = require('path')
const http = require('http')
const net = require('net')
const fs = require('fs')
const { spawn, spawnSync } = require('child_process')
const { app, BrowserWindow, ipcMain, dialog } = require('electron')

const FRONTEND_URL = process.env.CTL_DESKTOP_URL || 'http://127.0.0.1:5173'
const BACKEND_HOST = process.env.CTL_BACKEND_HOST || '127.0.0.1'
const BACKEND_PORT = Number(process.env.CTL_BACKEND_PORT || 7878)
const BACKEND_HEALTH = `http://${BACKEND_HOST}:${BACKEND_PORT}/api/health`
const BACKEND_API = process.env.CTL_API_BASE || `http://${BACKEND_HOST}:${BACKEND_PORT}/api`
const ACTIVE_LOCAL_RUN_STATES = new Set([
  'VALIDATING',
  'QUEUED',
  'STARTING',
  'RUNNING',
  'COLLECTING_ARTIFACTS',
  'VERIFYING',
  'CANCELLING',
])

const frontendDir = path.resolve(__dirname, '..')
// frontendDir = <repo>/gui/web/frontend, so repo root is three levels up.
const repoRoot = path.resolve(frontendDir, '..', '..', '..')

let backendProc = null
let frontendProc = null
let mainWindow = null
let allowWindowClose = false
let checkingWindowClose = false

async function trainerRequest(pathname, options = {}) {
  const response = await fetch(`${BACKEND_API}${pathname}`, {
    ...options,
    signal: AbortSignal.timeout(5000),
  })
  if (!response.ok) {
    throw new Error(`Trainer request failed with status ${response.status}`)
  }
  return response.json()
}

async function activeLocalRuns() {
  const payload = await trainerRequest('/trainer/runs')
  const runs = Array.isArray(payload && payload.runs) ? payload.runs : []
  return runs.filter((run) => ACTIVE_LOCAL_RUN_STATES.has(String(run.status || '')))
}

async function cancelLocalRunsAndWait(runs) {
  await Promise.all(
    runs.map((run) =>
      trainerRequest(`/trainer/runs/${encodeURIComponent(run.run_id)}/cancel`, {
        method: 'POST',
      }),
    ),
  )
  const deadline = Date.now() + 15000
  while (Date.now() < deadline) {
    const remaining = await activeLocalRuns()
    if (!remaining.length) return
    await new Promise((resolve) => setTimeout(resolve, 200))
  }
  throw new Error('Timed out waiting for durable local-run cancellation')
}

async function confirmWindowClose(win) {
  if (allowWindowClose || checkingWindowClose) return
  checkingWindowClose = true
  try {
    const runs = await activeLocalRuns()
    if (!runs.length) {
      allowWindowClose = true
      win.close()
      return
    }
    const hasTraining = runs.some((run) => !run.dry_run)
    const result = await dialog.showMessageBox(win, {
      type: 'warning',
      buttons: ['Keep the application open', hasTraining ? 'Cancel training and exit' : 'Cancel the dry run and exit'],
      defaultId: 0,
      cancelId: 0,
      noLink: true,
      title: hasTraining ? 'Local training is active' : 'Execution dry run is active',
      message: runs.length === 1
        ? (hasTraining ? 'A real local training run is active.' : 'A local execution dry run is active.')
        : `${runs.length} local execution runs are active.`,
      detail: 'The worker cannot continue after the desktop application exits.',
    })
    if (result.response !== 1) return
    await cancelLocalRunsAndWait(runs)
    allowWindowClose = true
    win.close()
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err)
    await dialog.showMessageBox(win, {
      type: 'error',
      buttons: ['Keep the application open'],
      title: 'Unable to close safely',
      message: 'The active local run could not be cancelled safely.',
      detail: message,
    })
  } finally {
    checkingWindowClose = false
  }
}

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

async function startBackend() {
  if (process.env.CTL_SKIP_BACKEND === '1') return
  await assertPortAvailable(BACKEND_HOST, BACKEND_PORT)

  const python = resolvePython()
  const args = [
    '-m',
    'uvicorn',
    'gui.web.backend.main:app',
    '--host',
    BACKEND_HOST,
    '--port',
    String(BACKEND_PORT),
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

function startFrontendDevServer() {
  if (process.env.CTL_SKIP_FRONTEND === '1') return
  if (process.env.CTL_DESKTOP_URL) return // user provides their own URL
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

/** Create the main desktop window that hosts the existing web UI. */
function createWindow() {
  allowWindowClose = false
  checkingWindowClose = false
  const win = new BrowserWindow({
    width: 1360,
    height: 800,
    webPreferences: {
      preload: path.join(__dirname, 'preload.cjs'),
      contextIsolation: true,
      nodeIntegration: false,
    },
  })

  win.loadURL(FRONTEND_URL)
  win.on('close', (event) => {
    if (allowWindowClose) return
    event.preventDefault()
    void confirmWindowClose(win)
  })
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

app.whenReady().then(async () => {
  try {
    await startBackend()
    startFrontendDevServer()

    // Wait for backend health + frontend availability before opening the window
    await Promise.all([waitForHttp(BACKEND_HEALTH, 90_000), waitForHttp(FRONTEND_URL, 90_000)])
    createWindow()
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err)
    console.error(err)
    dialog.showErrorBox('Crack-to-Label startup failed', message)
    app.quit()
    return
  }

  app.on('activate', () => {
    if (BrowserWindow.getAllWindows().length === 0) createWindow()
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

