const serverLifecycle = require('./playwright-server.cjs')

async function main() {
  const iterations = Number(process.argv[2] || 1)
  if (!Number.isInteger(iterations) || iterations < 1 || iterations > 10) {
    throw new Error('Lifecycle iterations must be an integer from 1 through 10.')
  }

  for (let index = 1; index <= iterations; index += 1) {
    const started = Date.now()
    process.stdout.write(`LIFECYCLE_${index}_SETUP_BEGIN\n`)
    const record = await serverLifecycle()
    process.stdout.write(
      `LIFECYCLE_${index}_READY pid=${record.pid} elapsed_ms=${Date.now() - started}\n`,
    )
    await serverLifecycle.teardown()
    process.stdout.write(
      `LIFECYCLE_${index}_TEARDOWN_DONE elapsed_ms=${Date.now() - started}\n`,
    )
  }
}

main().catch((error) => {
  process.stderr.write(`${error?.stack || error}\n`)
  process.exitCode = 1
})
