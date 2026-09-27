param(
    [Parameter(Mandatory = $true)]
    [ValidateSet("identity")]
    [string]$Action,

    [Parameter(Mandatory = $true)]
    [int]$TargetProcessId
)

$ErrorActionPreference = "Stop"

if ($Action -eq "identity") {
    $target = Get-Process -Id $TargetProcessId -ErrorAction SilentlyContinue
    if (-not $target) {
        [Console]::Write("missing")
        exit 0
    }

    $startIdentity = $target.StartTime.ToUniversalTime().Ticks.ToString()
    [Console]::Write("$startIdentity|$($target.Path)")
}
