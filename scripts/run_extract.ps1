param(
    [Parameter(Mandatory = $true)]
    [string]$Quarter,
    [switch]$Report
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

if (Test-Path (Join-Path $Root ".env")) {
    Get-Content (Join-Path $Root ".env") | ForEach-Object {
        if ($_ -match "^\s*#" -or $_ -notmatch "=") { return }
        $name, $value = $_.Split("=", 2)
        [Environment]::SetEnvironmentVariable($name.Trim(), $value.Trim().Trim('"'), "Process")
    }
}

uv run signal4orge extract --quarter $Quarter
if ($Report) {
    uv run python -m research.reports.goldmine.report_v5
}
