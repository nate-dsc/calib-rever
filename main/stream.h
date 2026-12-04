/**
 * @file stream.h
 * @brief Stream da câmera e do ToF para a calibração manual ao vivo (comandos STREAM e STOP).
 *
 * Pacotes (no framing de usb_link.h, little-endian):
 *   STREAM_JPEG  [u32 frame_id] [u32 t_ms] [u16 img_w] [u16 img_h] [u32 total_len] [u32 offset] [dados]
 *                (pedaços de até STREAM_CHUNK_BYTES, em ordem; o JPEG está completo quando offset + dados = total_len)
 *   STREAM_TOF   [u32 tof_id] [u32 t_ms] [i16 distance_mm x 64, ordem crua do ULD] [u8 target_status x 64]
 *   STREAM_END   [u32 frames] [u32 tof_frames] [u32 frames_dropped]; status = motivo
 * t_ms é a base de esp_timer_get_time() / 1000, a mesma nos dois sensores. Pacotes do ToF são intercalados entre
 * os pedaços do JPEG. O stream termina com STOP, falha de envio (host parou de ler), falha de um sensor ou
 * STREAM_MAX_S; em todos os casos a câmera volta ao standby e o ToF ao sleep.
 */
#pragma once

#include <stdbool.h>
#include "esp_err.h"
#include "camera.h"

/**
 * @brief Cria a vTaskStream.
 * @return ESP_OK em caso de sucesso, ou código de erro em falha.
 */
esp_err_t stream_task_init(void);

/**
 * @brief Inicia o stream. Chamar só depois de capture_try_begin() ter devolvido true;
 *        a vTaskStream libera com capture_end() quando o stream termina.
 */
void stream_trigger(const camera_window_t *window, int quality);

/**
 * @brief Pede o fim do stream; a vTaskStream responde com STREAM_END.
 * @return false se não há stream ativo.
 */
bool stream_request_stop(void);

/**
 * @brief Responde STREAM_END ok com contadores zerados (STOP sem stream ativo).
 */
void stream_send_idle_end(void);
