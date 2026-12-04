/**
 * @file l5cx.h
 * @brief Controle e captura do VL53L5CX (8x8). O sensor fica no modo sleep do ULD fora das capturas.
 *
 * Diferente do app_v2, a grade é entregue crua, na ordem do ULD e sem L5CX_VFLIP/L5CX_HFLIP:
 * a orientação é decidida no app de calibração.
 */
#pragma once

#include <stdint.h>
#include "esp_err.h"

#define TOF_GRID 8
#define TOF_ZONES (TOF_GRID * TOF_GRID)

typedef struct {
    int64_t timestamp_us;              ///< Instante em que a leitura ficou pronta, na base de esp_timer_get_time()
    int16_t distance_mm[TOF_ZONES];    ///< Distância planar de cada zona, ordem crua do ULD (índice = r*8 + c)
    uint8_t target_status[TOF_ZONES];  ///< target_status do ULD de cada zona (5 ou 9 = válida)
} l5cx_frame_t;

/**
 * @brief Cria a vTaskL5CX. O sensor é inicializado pela tarefa e deixado em sleep.
 * @return ESP_OK em caso de sucesso, ou código de erro em falha.
 */
esp_err_t l5cx_task_init(void);

/**
 * @brief Acorda o sensor e inicia o ranging. As leituras passam a ser guardadas com o instante de cada uma.
 * @return ESP_OK, ESP_ERR_TIMEOUT se o sensor não respondeu em timeout_ms, ou o erro do sensor.
 */
esp_err_t l5cx_start(uint32_t timeout_ms);

/**
 * @brief Para o ranging e coloca o sensor em sleep.
 */
esp_err_t l5cx_stop(uint32_t timeout_ms);

/** Leituras combinadas em torno do instante de um quadro */
typedef struct {
    int64_t timestamp_us;              ///< Instante da leitura mais próxima do quadro
    int samples;                       ///< Leituras combinadas
    int16_t distance_mm[TOF_ZONES];    ///< samples = 1: leitura crua; > 1: mediana das leituras válidas
    uint8_t target_status[TOF_ZONES];  ///< samples = 1: status cru; > 1: 5 se ao menos metade é válida, senão 255
    uint16_t std_01mm[TOF_ZONES];      ///< Desvio padrão das leituras válidas, em 0,1 mm (0 se samples = 1)
    uint8_t n_valid[TOF_ZONES];        ///< Leituras válidas de cada zona
} l5cx_result_t;

/**
 * @brief Combina as samples leituras mais próximas do instante dado, entre as feitas desde l5cx_start.
 *
 * Espera até existir uma leitura posterior ao instante e ao menos samples leituras no histórico,
 * ou até o timeout; no timeout, usa as leituras que houver.
 *
 * @param timestamp_us  Instante de referência (início do quadro da câmera).
 * @param samples       Leituras a combinar, de 1 a L5CX_HISTORY.
 * @param timeout_ms    Tempo máximo de espera.
 * @param out           Saída.
 * @return ESP_OK, ou ESP_ERR_TIMEOUT se não há nenhuma leitura.
 */
esp_err_t l5cx_get_samples(int64_t timestamp_us, int samples, uint32_t timeout_ms, l5cx_result_t *out);

/**
 * @brief Leitura mais recente, se for posterior ao instante dado (stream).
 * @param after_us  Só serve uma leitura com timestamp_us > after_us.
 * @return ESP_OK, ou ESP_ERR_NOT_FOUND se ainda não há leitura nova.
 */
esp_err_t l5cx_get_latest(int64_t after_us, l5cx_frame_t *out);
