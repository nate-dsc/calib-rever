/**
 * @file usb_link.h
 * @brief Comunicação com o host pelo USB Serial/JTAG: recebe os comandos e envia as respostas.
 *
 * Comandos (texto, uma linha terminada em \n; linhas desconhecidas são ignoradas):
 *   INFO                           configuração do firmware, identidade da placa e calibração gravada, em JSON
 *   IDENTIFY                       pisca o LED da placa por STATUS_LED_IDENTIFY_MS; responde kind IDENTIFY sem
 *                                  payload, mesmo durante uma captura
 *   CAPTURE_FULL [n]               sensor inteiro (0, 0, 2560x1920) escalado para 1600x1200
 *   CAPTURE_CROP <x> <y> <l> [n]   janela quadrada em pixels do sensor (pares, l >= 1024), escalada para 1024x1024
 *   CALIB_SET <hex>                grava na NVS a calibração do blob (formato em app_v2/shared/board_calib.h);
 *                                  vale para este firmware e para o app_v2 (mesma partição nvs)
 *   CALIB_CLEAR                    apaga a calibração da NVS: volta para a do board_config.h
 * n (1 a TOF_SAMPLES_MAX, padrão 1) = leituras do ToF combinadas em torno do quadro.
 * CALIB_SET/CALIB_CLEAR respondem kind CALIB sem payload; status 6 a 10 = motivo da recusa (usb_status_t).
 *
 * Resposta (binária, little-endian), exatamente uma por comando:
 *   [u32 magic_start] [u16 kind] [u16 status] [u32 payload_len] [payload] [u32 crc32] [u32 magic_end]
 * payload_len é 0 em caso de erro. O crc32 é o do payload (igual a zlib.crc32).
 *
 * Payload de INFO: JSON em UTF-8. Desde a calib_v2 traz a placa (board_id, board_name, led_rgb) e a calibração
 * em uso (calib_id, crop_ref, flips, intrínsecos, pose): a da NVS ou, sem ela, a do board_config.h com que o
 * firmware foi compilado. calib_source = "nvs" ou "firmware"; calib_fallback = por que a NVS não está em uso;
 * calib_id_firmware = calib_id do board_config.h compilado; calib_store = aceita CALIB_SET/CALIB_CLEAR.
 * Payload de FRAME:
 *   [u16 img_w] [u16 img_h] [u16 win_x] [u16 win_y] [u16 win_w] [u16 win_h] [i16 skew_ms] [u16 tof_samples]
 *   [u32 jpeg_len] [jpeg] [i16 distance_mm x 64, ordem crua do ULD] [u8 target_status x 64]
 *   e, se tof_samples > 1: [u16 std_01mm x 64] [u8 n_valid x 64]
 * Com tof_samples > 1, distance_mm é a mediana das leituras válidas e target_status é 5 (ao menos metade
 * válida) ou 255.
 *
 * Stream (ver stream.h):
 *   BENCH <kB>                     kB·1024 bytes de padrão fixo (kind BENCH), para medir a banda do USB
 *   STREAM [800|1600] [q]          sensor inteiro escalado para 1600x1200 (padrão) ou 800x600, qualidade q
 *   STOP                           encerra o stream; sem stream, responde STREAM_END ok com contadores zerados
 * Durante o stream chegam, sem pedido, pacotes STREAM_JPEG (o JPEG em pedaços) e STREAM_TOF, até um STREAM_END.
 */
#pragma once

#include <stddef.h>
#include <stdint.h>
#include "esp_err.h"
#include "camera.h"
#include "l5cx.h"

typedef enum {
    USB_KIND_INFO = 1,
    USB_KIND_FRAME = 2,
    USB_KIND_STREAM_JPEG = 3,  ///< Pedaço de um JPEG do stream
    USB_KIND_STREAM_TOF = 4,   ///< Leitura do ToF do stream
    USB_KIND_STREAM_END = 5,   ///< Fim do stream (status = motivo), ou erro do comando STREAM
    USB_KIND_BENCH = 6,
    USB_KIND_IDENTIFY = 7,     ///< Resposta do IDENTIFY, sem payload
    USB_KIND_CALIB = 8,        ///< Resposta de CALIB_SET/CALIB_CLEAR, sem payload
} usb_kind_t;

typedef enum {
    USB_STATUS_OK = 0,
    USB_STATUS_BUSY = 1,            ///< Captura anterior em andamento
    USB_STATUS_CAPTURE_FAILED = 2,  ///< Falha de captura após esgotar as tentativas
    USB_STATUS_INVALID_ARG = 3,     ///< Argumento inválido
    USB_STATUS_NO_MEM = 4,          ///< Falta de memória
    USB_STATUS_TIME_LIMIT = 5,      ///< Stream encerrado por STREAM_MAX_S
    USB_STATUS_CALIB_FORMAT = 6,    ///< CALIB_SET: hex, tamanho, magic ou versão do blob
    USB_STATUS_CALIB_CRC = 7,       ///< CALIB_SET: CRC do blob
    USB_STATUS_CALIB_WRONG_BOARD = 8, ///< CALIB_SET: blob de outra placa
    USB_STATUS_CALIB_INVALID = 9,   ///< CALIB_SET: valores fora da faixa
    USB_STATUS_CALIB_STORAGE = 10,  ///< CALIB_SET/CALIB_CLEAR: falha da NVS
} usb_status_t;

/** Trecho do payload; o payload é a concatenação dos trechos */
typedef struct {
    const void *data;
    size_t len;
} usb_segment_t;

/**
 * @brief Instala o driver USB Serial/JTAG e cria a vTaskUSB.
 * @return ESP_OK em caso de sucesso, ou código de erro em falha.
 */
esp_err_t usb_link_task_init(void);

/**
 * @brief Envia uma resposta sem payload.
 * @return ESP_OK se transmitido, ESP_ERR_TIMEOUT se o host não consumiu os dados em USB_TX_TIMEOUT_MS.
 */
esp_err_t usb_link_send_error(usb_kind_t kind, usb_status_t status);

/**
 * @brief Envia um pacote do stream, com STREAM_TX_TIMEOUT_MS e sem esperar o host consumir os dados.
 * @return ESP_OK, ou ESP_ERR_TIMEOUT se o host parou de ler.
 */
esp_err_t usb_link_send_stream(usb_kind_t kind, usb_status_t status, const usb_segment_t *segments, int count);

/**
 * @brief Envia uma resposta FRAME de sucesso.
 * @param window  Janela usada (pixels do sensor) e tamanho da imagem.
 * @param tof     Leituras do ToF, ordem crua do ULD.
 */
esp_err_t usb_link_send_frame(const camera_window_t *window,
                              int16_t skew_ms,
                              const uint8_t *jpeg,
                              size_t jpeg_len,
                              const l5cx_result_t *tof);
