# Uso:  .\build_exe.ps1
# Empacota o app de calibracao (tools\calib_app.py) num executavel unico: dist\CalibApp.exe
# Requer: pip install pyinstaller (e as dependencias de tools\requirements.txt)
# O .exe nao precisa do app_v2: a calibracao vem das placas (INFO) e vai para a NVS delas. Ele usa a primeira pasta
# results\ que achar subindo da pasta dele (em calib_v2\dist\ usa calib_v2\results); sem nenhuma, cria ao lado do .exe.
# O app_v2\tools so e preciso aqui, na hora de empacotar (board_calib.py entra no .exe).
# torch/torchvision/tensorboard/sympy estao instalados neste Python e entram por imports opcionais do scipy/matplotlib;
# o app nao usa nenhum deles (sem excluir, o .exe passa de 240 MB).
# A pasta de trabalho do PyInstaller fica no TEMP para nao misturar com build\ do ESP-IDF.
# Sem $ErrorActionPreference = "Stop": o PyInstaller escreve o log no stderr; vale o codigo de saida dele
Set-Location $PSScriptRoot

$work = Join-Path $env:TEMP "calib_v2_exe_build"
python -m PyInstaller --noconfirm --clean --onefile --windowed `
    --name CalibApp `
    --paths tools `
    --paths ..\app_v2\tools `
    --hidden-import board_calib `
    --exclude-module pytest `
    --exclude-module torch `
    --exclude-module torchvision `
    --exclude-module tensorboard `
    --exclude-module sympy `
    --distpath dist `
    --workpath $work `
    --specpath $work `
    tools\calib_app.py
exit $LASTEXITCODE
