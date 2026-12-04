# calib_v2

Calibração das duas placas (A e B) do [R.E.V.E.R](https://github.com/nate-dsc/rever).

O `calib_v2` tem duas partes:

- **Firmware de calibração** (ESP-IDF, C++): é gravado nas placas só durante a calibração. Ele entrega a imagem
  do campo completo da câmera OV5640 (1600x1200) junto com a grade crua do sensor ToF VL53L5CX, e também o recorte
  1024² que o app_v2 usa.
- **App de calibração** (Python, roda no PC): com as duas placas conectadas, ele faz:
  - o alinhamento câmera ↔ ToF de cada placa (janela do recorte e flips do ToF);
  - os intrínsecos da câmera, com um tabuleiro ChArUco;
  - a pose de B em relação a A (`T_A←B`).

  O resultado vai para a NVS das placas.

Depois da calibração, as duas placas voltam para o firmware do app_v2. A gravação do app_v2 não apaga a NVS, então
a calibração continua na placa.

## Dependência do app_v2

O `calib_v2` precisa da pasta `app_v2` ao lado dele (`../app_v2`). Ele usa três coisas dela:

| Do app_v2 | Usado por | Para quê |
|---|---|---|
| `boards/<A\|B>/board_config.h` | firmware | Identidade da placa, cor do LED, flips da câmera e calibração compilada |
| `shared/board_calib.*` | firmware | Formato da calibração na NVS, o mesmo do app_v2 |
| `tools/board_calib.py` | app | Monta o blob da calibração gravado por `CALIB_SET` |

O formato das saídas (bloco CALIB e `rig.json`) está em `app_v2/CALIB_RIG_SPEC.md`.

## Estrutura

| Pasta / arquivo | Conteúdo |
|---|---|
| `main/` | Código do firmware: câmera, ToF, captura sincronizada, stream e protocolo USB |
| `tools/` | App de calibração e módulos que ele usa (ver abaixo) |
| `build.ps1` | Build, gravação e monitor do firmware no Windows |
| `build_exe.ps1` | Empacota o app num executável único (`dist\CalibApp.exe`) |
| `partitions.csv`, `sdkconfig.defaults` | Tabela de partições (flash de 16 MB) e configuração base do ESP-IDF |

## Firmware

### Hardware

O hardware é o mesmo do app_v2. Os pinos estão em `main/app_config.h`.

- ESP32-S3 com 16 MB de flash e 8 MB de PSRAM octal
- Câmera OV5640 (SCCB na I2C 1)
- Sensor ToF VL53L5CX (I2C 0)
- LED WS2812 com a cor da placa
- Dois cabos USB por placa:
  - USB nativo (USB Serial/JTAG): comandos e dados do app
  - Conversor USB-serial na UART0: gravação e logs

### Requisitos

- ESP-IDF 5.4 ou mais novo. O `build.ps1` aponta para uma instalação em `C:\esp\v6.1-beta1` e `C:\Espressif`. Se a
  sua estiver em outro lugar, ajuste os caminhos no começo do script.
- As dependências (`vl53l5cx`, `esp32-camera`) são baixadas pelo Component Manager na primeira build. Elas estão
  em `main/idf_component.yml`, com as versões travadas em `dependencies.lock`.

### Build e gravação

```powershell
.\build.ps1 build -Board A               # só compila
.\build.ps1 all   -Board A -Port COM5    # compila e grava
.\build.ps1 monitor -Board A -Port COM5  # log pela UART
```

- `-Board` escolhe a placa (`A` ou `B`). O `board_config.h` vem de `../app_v2/boards/<Board>/`.
- Cada placa compila em `build/<Board>`.
- Grave cada placa com o seu próprio firmware: o app identifica a placa pelo `INFO`.

Sem o script, com o ambiente do ESP-IDF ativo:

```
idf.py -B build/A -DBOARD=A build
```

Se o `app_v2` estiver em outro lugar, passe `-DAPP_V2_DIR=<caminho>`.

## App de calibração

### Instalação

```
pip install -r tools/requirements.txt
```

### Uso

```
python tools/calib_app.py
```

1. Grave o firmware de calibração nas duas placas e conecte as duas pelo USB nativo.
2. Clique em "Detectar placas". O app descobre qual porta é a A e qual é a B pelo `INFO`.
3. Escolha a placa ativa no topo e faça o fluxo dela:
   1. capture o campo completo e confira os flips e o alinhamento do ToF;
   2. na aba ChArUco, calibre a câmera e otimize o ToF;
   3. verifique o recorte na placa.
4. Na aba Rig, com as duas placas presas no suporte definitivo:
   1. capture 8 pares ou mais do tabuleiro, visto pelas duas câmeras;
   2. clique em "Calcular pose" e confira os critérios de aceite;
   3. clique em "Aplicar nas placas…".
5. Grave o app_v2 nas duas placas (`.\build.ps1 flash -Board A|B`, na pasta do app_v2).

O passo a passo completo, com distâncias, número de poses e critérios de aceite, está na ajuda do app e no início de
`tools/calib_app.py`.

O tabuleiro ChArUco pode ser gerado no próprio app ("Gerar tabuleiro…"). Imprima em 100% e meça o lado do quadrado
com régua.

### Linha de comando

O `calib_protocol.py` também serve para testar o firmware sem o app:

```
python tools/calib_protocol.py detect                 # porta de cada placa
python tools/calib_protocol.py --board B identify     # pisca o LED da placa B
python tools/calib_protocol.py --board A info
python tools/calib_protocol.py full --save results/   # uma captura de campo completo
python tools/calib_protocol.py pair 10                # 10 capturas simultâneas nas duas placas
python tools/calib_protocol.py --board A calib-set ../app_v2/boards/A/board_config.h
python tools/calib_protocol.py --board A calib-clear  # volta para a calibração compilada
```

A lista completa de comandos está no início do arquivo.

### Arquivos gerados

Tudo vai para `results/`:

- `results/<placa>/`: exportação de cada placa e sessões ChArUco (`charuco_<data>/`, podem ser reabertas no app);
- `results/rig_<data>/`: sessões do rig;
- cópia do bloco CALIB de cada placa, para atualizar o `board_config.h` do app_v2;
- o `rig.json`.

A pasta `results/` não entra no repositório.

### Executável para Windows

```powershell
pip install pyinstaller
.\build_exe.ps1     # gera dist\CalibApp.exe
```

O executável não precisa do app_v2 para rodar. O `board_calib.py` entra no `.exe` na hora de empacotar, então o
app_v2 só é necessário nesse momento. O `.exe` usa a primeira pasta `results/` que encontrar subindo a partir da
pasta dele. Se não encontrar nenhuma, cria uma ao lado do `.exe`.

### Módulos

| Arquivo | Função |
|---|---|
| `calib_app.py` | Interface gráfica (Tkinter + Matplotlib) e fluxo de cada placa |
| `calib_app_charuco.py` | Aba ChArUco |
| `calib_app_rig.py` | Aba Rig |
| `calib_protocol.py` | Protocolo serial com o firmware (descrito no início do arquivo) e linha de comando |
| `calib_geometry.py` | Geometria câmera ↔ ToF: recorte, projeção das zonas, bloco CALIB |
| `calib_charuco.py` | Detecção do tabuleiro e calibração dos intrínsecos (OpenCV) |
| `calib_extrinsic.py` | Ajuste do extrínseco do ToF com o ChArUco |
| `calib_rig.py` | Pose de B em relação a A: média por posição e refino conjunto |

### Testes

```
python -m pytest tools
```

O `calib_sim.py` gera as cenas sintéticas que os testes usam.
