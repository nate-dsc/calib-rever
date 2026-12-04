# Uso:  .\build.ps1 [build|flash|all|monitor] [-Board A] [-Port COM5]
# -Board escolhe o board_config.h do app_v2 (..\app_v2\boards\<Board>\): identidade, cor do LED e flips da câmera
# Cada placa tem a sua pasta de build (build/<Board>)
# Gravação e monitor pela UART0 (conversor USB-serial); o protocolo usa o USB nativo
param (
    [string]$Action = "build",
    [string]$Board = "A",
    [string]$Port = "COM5"
)

$env:IDF_PYTHON_ENV_PATH = "C:\Espressif\tools\python\v6.1-beta1\venv"
$env:IDF_TOOLS_PATH = "C:\Espressif"
$lines = & "C:\Espressif\tools\python\v6.1-beta1\venv\Scripts\python.exe" C:\esp\v6.1-beta1\esp-idf\tools\activate.py --export
$ps1 = ($lines | Where-Object { $_ -like "*.ps1" })
if (-not $ps1 -or -not (Test-Path $ps1)) {
    Write-Error "Could not find activation script: $ps1"
    exit 1
}
. $ps1

Set-Location $PSScriptRoot

$boards = Join-Path $PSScriptRoot "..\app_v2\boards"
if (-not (Test-Path (Join-Path $boards "$Board\board_config.h"))) {
    $known = if (Test-Path $boards) { (Get-ChildItem $boards -Directory).Name -join ', ' } else { "nenhuma ($boards não existe)" }
    Write-Error "Pacote de placa inexistente: ..\app_v2\boards\$Board (placas: $known)"
    exit 1
}
$buildArgs = @("-B", "build/$Board", "-DBOARD=$Board")

if ($Action -eq "build") {
    idf.py @buildArgs build
} elseif ($Action -eq "flash") {
    idf.py @buildArgs -p $Port flash
} elseif ($Action -eq "all") {
    idf.py @buildArgs -p $Port build flash
} elseif ($Action -eq "monitor") {
    idf.py @buildArgs -p $Port monitor
}
exit $LASTEXITCODE
