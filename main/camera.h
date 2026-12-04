/**
 * @file camera.h
 * @brief Controle e captura do OV5640. A câmera fica em software standby fora das capturas.
 *
 * Diferente do app_v2, a janela não é fixa: cada pedido de captura informa a janela do sensor e o tamanho
 * de saída. A janela é aplicada com camera_set_window, com a mesma fórmula do app_v2.
 */
#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "esp_err.h"

/* Margens e temporização do modo 4:3 do driver (ratio_table do ov5640_settings.h), iguais às do app_v2 */
#define OV5640_ISP_OFFSET_X   32
#define OV5640_ISP_OFFSET_Y   16
#define OV5640_TOTAL_X        2844
#define OV5640_TOTAL_Y        1968

/** Janela na área útil do sensor (CAMERA_SENSOR_WIDTH x CAMERA_SENSOR_HEIGHT) e tamanho do JPEG entregue */
typedef struct {
    uint16_t start_x;
    uint16_t start_y;
    uint16_t src_w;
    uint16_t src_h;
    uint16_t out_w;
    uint16_t out_h;
} camera_window_t;

typedef struct {
    uint32_t seq;          ///< Identificador do pedido que gerou o resultado
    esp_err_t err;         ///< ESP_OK se jpeg é válido
    uint8_t *jpeg;         ///< Cópia do JPEG na PSRAM. Quem recebe libera com heap_caps_free
    size_t jpeg_len;
    int64_t timestamp_us;  ///< Início do quadro, na base de esp_timer_get_time()
} camera_result_t;

/**
 * @brief Cria a vTaskCamera. O sensor é inicializado pela tarefa e deixado em standby.
 * @return ESP_OK em caso de sucesso, ou código de erro em falha.
 */
esp_err_t camera_task_init(void);

/**
 * @brief Pede uma captura: aplicar a janela, sair do standby, descartar os quadros de ajuste,
 *        capturar e voltar ao standby.
 * @param seq     Identificador do pedido, devolvido no resultado.
 * @param window  Janela do sensor e tamanho de saída.
 */
void camera_request_capture(uint32_t seq, const camera_window_t *window);

/**
 * @brief Espera o resultado do pedido seq. Resultados de pedidos anteriores são descartados.
 * @return false se o resultado não chegou em timeout_ms.
 */
bool camera_wait_result(uint32_t seq, camera_result_t *result, uint32_t timeout_ms);

/**
 * @brief Inicia o stream: aplica a janela e a qualidade, descarta os quadros de ajuste e passa a publicar
 *        cada quadro. Só o mais recente fica guardado; os não retirados são descartados e contados.
 *        Um pedido de captura também encerra o stream (e é atendido em seguida).
 * @param quality  Qualidade do JPEG (0-63). A próxima captura volta à CALIB_JPEG_QUALITY.
 */
void camera_stream_start(const camera_window_t *window, int quality);

/**
 * @brief Retira o quadro mais recente do stream. err != ESP_OK indica que o stream parou por falha.
 * @return false se nenhum quadro chegou em timeout_ms.
 */
bool camera_stream_take(camera_result_t *result, uint32_t timeout_ms);

/**
 * @brief Encerra o stream e volta ao standby. Libera os quadros não retirados.
 * @return ESP_OK, ou ESP_ERR_TIMEOUT se a tarefa da câmera não confirmou em timeout_ms.
 */
esp_err_t camera_stream_stop(uint32_t timeout_ms);

/** Quadros do stream descartados por não terem sido retirados a tempo, desde o último camera_stream_start */
uint32_t camera_stream_dropped(void);

/**
 * @brief A calibração mudou (CALIB_SET/CALIB_CLEAR): a próxima captura ou stream reaplica a janela com os flips
 *        de board_calib_get(). Chamar com a captura livre.
 */
void camera_request_reconfigure(void);
