/**
 * @file app_config.h
 * @brief Configuração do firmware de calibração das duas placas (A e B) do app_v2.
 *
 * Pinos, XCLK, constantes do OV5640 e configuração do ToF são iguais aos do app_v2: a calibração só vale para
 * ele se a câmera e o sensor forem configurados da mesma forma. A identidade da placa vem do board_config.h do
 * próprio app_v2 (../app_v2/boards/<placa>/, escolhido na build com -DBOARD). Os flips da câmera vêm da
 * calibração em uso: a da NVS (gravada por CALIB_SET, compartilhada com o app_v2) ou, sem ela, a do
 * board_config.h (app_v2/shared/board_calib.h).
 * Diferente do app_v2, a janela da câmera é escolhida por comando (ver usb_link.h), a grade do ToF sai crua
 * (sem os flips do ToF) e a janela da calibração (crop_ref) só é informada no INFO.
 */
#pragma once

#include "board_config.h"

#define CALIB_FIRMWARE_VERSION  "calib_v2 2.0"
#define CALIB_FRAME_FORMAT      2 ///< 2 = FRAME com tof_samples e, se > 1, desvio e contagem por zona

/* ---------------------------------------------------------------- Janelas */

// Área útil do OV5640 no modo 4:3 do driver esp32-camera
#define CAMERA_SENSOR_WIDTH    2560
#define CAMERA_SENSOR_HEIGHT   1920

#define CALIB_FULL_WIDTH       1600 ///< Imagem de referência: sensor inteiro escalado (CAPTURE_FULL)
#define CALIB_FULL_HEIGHT      1200
#define CROP_SIZE              1024 ///< Lado da imagem de CAPTURE_CROP, igual ao CROP_SIZE do app_v2

/* ---------------------------------------------------------------- Câmera */

#define CAM_PIN_PWDN    -1
#define CAM_PIN_RESET   -1
#define CAM_PIN_XCLK    15
#define CAM_PIN_SIOD    4
#define CAM_PIN_SIOC    5
#define CAM_PIN_D7      16
#define CAM_PIN_D6      17
#define CAM_PIN_D5      18
#define CAM_PIN_D4      12
#define CAM_PIN_D3      10
#define CAM_PIN_D2      8
#define CAM_PIN_D1      9
#define CAM_PIN_D0      11
#define CAM_PIN_VSYNC   6
#define CAM_PIN_HREF    7
#define CAM_PIN_PCLK    13

#define CAMERA_XCLK_HZ             20000000
/**
 * 0-63, menor = maior qualidade. Maior que a do app_v2 (5) para a imagem 1600x1200 caber com folga no
 * framebuffer JPEG (1 MB, CONFIG_CAMERA_JPEG_MODE_FRAME_SIZE no sdkconfig.defaults). Na qualidade 10, com o
 * ChArUco na cena, o quadro chega a cerca de 365 kB.
 */
#define CALIB_JPEG_QUALITY         10
// CAMERA_VFLIP e CAMERA_HFLIP vêm do board_config.h da placa (iguais aos da produção)
#define CAMERA_WARMUP_FRAMES       5    ///< Quadros descartados para ajuste de exposição/ganho/balanço de branco
#define CAMERA_WINDOW_SETTLE_FRAMES 2   ///< Quadros descartados a mais depois de trocar a janela
#define CAMERA_WARMUP_TIMEOUT_MS   2500 ///< Tempo máximo do ajuste da câmera (a 1600x1200 o sensor faz ~3 quadros/s)
#define CAMERA_CAPTURE_TIMEOUT_MS  1000 ///< Timeout da captura de um quadro

/* ---------------------------------------------------------------- VL53L5CX */

#define L5CX_PIN_SCL   41
#define L5CX_PIN_SDA   42
#define L5CX_PIN_LPN   14

#define L5CX_RANGING_FREQ_HZ    10
#define L5CX_START_TIMEOUT_MS   1000 ///< Timeout para acordar o sensor e iniciar o ranging
#define L5CX_READ_TIMEOUT_MS    500  ///< Timeout de uma leitura do sensor
#define L5CX_POLL_MS            5    ///< Intervalo entre consultas de dado pronto
#define L5CX_HISTORY            32   ///< Leituras guardadas durante o ranging (3,2 s a 10 Hz)
#define L5CX_STATUS_VALID_A     5    ///< target_status de zona válida
#define L5CX_STATUS_VALID_B     9    ///< target_status de zona válida
#define L5CX_STATUS_INVALID     255  ///< target_status das zonas sem leituras válidas suficientes
#define TOF_SAMPLES_MAX         L5CX_HISTORY ///< Máximo de leituras combinadas por captura

/* ---------------------------------------------------------------- Captura */

#define CAPTURE_MAX_SKEW_MS   150   ///< Defasagem máxima entre a captura da câmera e a do sensor
#define CAPTURE_MAX_RETRIES   3     ///< Novas tentativas de captura antes de abortar
#define CAPTURE_DEADLINE_MS   8000  ///< Prazo para iniciar uma nova tentativa (o host espera 15 s pela resposta)

/* ---------------------------------------------------------------- Stream */

#define STREAM_HALF_WIDTH       800   ///< Largura alternativa do stream (800x600, mesma janela do sensor)
#define STREAM_QUALITY_MIN      5
#define STREAM_QUALITY_MAX      30
#define STREAM_CHUNK_BYTES      16384 ///< Pedaço do JPEG por pacote; o ToF é intercalado entre pedaços
#define STREAM_MAX_S            300   ///< Sem pino de power down, a câmera não pode ficar ligada indefinidamente
#define STREAM_TX_TIMEOUT_MS    1000  ///< Host parou de ler: o stream termina
#define STREAM_IDLE_MS          5     ///< Espera quando não há nada a enviar
#define STREAM_CAMERA_TIMEOUT_MS 5000 ///< Sem quadro da câmera por esse tempo: falha
#define STREAM_TOF_TIMEOUT_MS   1500  ///< Sem leitura do ToF por esse tempo: falha
#define STREAM_STOP_TIMEOUT_MS  1500  ///< Espera da câmera e do ToF para parar
#define CAMERA_STREAM_MAX_FAILURES 3  ///< Quadros inválidos seguidos que encerram o stream
#define USB_BENCH_MAX_KB        1024

/* ---------------------------------------------------------------- LED de status */

/**
 * WS2812 da placa (status_led.h), como no app_v2: acende na cor BOARD_LED_RGB para distinguir as placas.
 * Apaga durante a captura e o stream, para não refletir no tabuleiro nem tingir a imagem.
 */
#define STATUS_LED_GPIO               48
#define STATUS_LED_BRIGHTNESS         26    ///< Brilho normal, 0-255 aplicado à cor (~10%)
#define STATUS_LED_IDENTIFY_BRIGHTNESS 160  ///< Brilho do IDENTIFY
#define STATUS_LED_IDENTIFY_MS        3000  ///< Duração do IDENTIFY
#define STATUS_LED_PERIOD_MS          20    ///< Intervalo de atualização do LED
#define STATUS_LED_ERROR_RGB          0xFF0000u

/* ---------------------------------------------------------------- USB */

#define USB_FRAME_MAGIC_START   0xA55AAA55u
#define USB_FRAME_MAGIC_END     0x55AA5AA5u
#define USB_TX_TIMEOUT_MS       5000 ///< Timeout de escrita no USB (host desconectado)

/* ---------------------------------------------------------------- Validação */

static_assert(CALIB_FULL_WIDTH * CAMERA_SENSOR_HEIGHT == CALIB_FULL_HEIGHT * CAMERA_SENSOR_WIDTH,
              "A imagem de referencia deve ter a proporcao do sensor");
static_assert(CROP_SIZE % 8 == 0, "CROP_SIZE deve ser multiplo de 8");
static_assert(CAMERA_WARMUP_FRAMES >= 1, "O primeiro quadro apos o standby e sempre antigo");
static_assert(BOARD_ID == 0 || BOARD_ID == 1, "BOARD_ID deve ser 0 (A) ou 1 (B)");
static_assert(sizeof(BOARD_NAME) <= 8, "BOARD_NAME deve ter no maximo 7 caracteres");
static_assert(BOARD_LED_RGB <= 0xFFFFFFu, "BOARD_LED_RGB deve ser 0xRRGGBB");
static_assert(CAMERA_VFLIP <= 1 && CAMERA_HFLIP <= 1 && L5CX_VFLIP <= 1 && L5CX_HFLIP <= 1, "Flips devem ser 0 ou 1");
static_assert(CROP_REF_WIDTH * CAMERA_SENSOR_HEIGHT == CROP_REF_HEIGHT * CAMERA_SENSOR_WIDTH,
              "A imagem de referencia do board_config.h deve ter a proporcao do sensor");
static_assert(STATUS_LED_GPIO != CAM_PIN_XCLK && STATUS_LED_GPIO != CAM_PIN_SIOD && STATUS_LED_GPIO != CAM_PIN_SIOC &&
              STATUS_LED_GPIO != CAM_PIN_D7 && STATUS_LED_GPIO != CAM_PIN_D6 && STATUS_LED_GPIO != CAM_PIN_D5 &&
              STATUS_LED_GPIO != CAM_PIN_D4 && STATUS_LED_GPIO != CAM_PIN_D3 && STATUS_LED_GPIO != CAM_PIN_D2 &&
              STATUS_LED_GPIO != CAM_PIN_D1 && STATUS_LED_GPIO != CAM_PIN_D0 && STATUS_LED_GPIO != CAM_PIN_VSYNC &&
              STATUS_LED_GPIO != CAM_PIN_HREF && STATUS_LED_GPIO != CAM_PIN_PCLK && STATUS_LED_GPIO != L5CX_PIN_SCL &&
              STATUS_LED_GPIO != L5CX_PIN_SDA && STATUS_LED_GPIO != L5CX_PIN_LPN,
              "STATUS_LED_GPIO colide com um pino da camera ou do ToF");
