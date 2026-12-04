/**
 * @file capture.h
 * @brief Orquestra a captura simultânea da câmera e do sensor, com novas tentativas em caso de falha,
 *        e envia a resposta FRAME ao host.
 */
#pragma once

#include <stdbool.h>
#include "esp_err.h"
#include "camera.h"

/**
 * @brief Cria a vTaskCapture.
 * @return ESP_OK em caso de sucesso, ou código de erro em falha.
 */
esp_err_t capture_task_init(void);

/**
 * @brief Marca o início de um comando.
 * @return false se já há uma captura em andamento.
 */
bool capture_try_begin(void);

/**
 * @brief Libera para o próximo comando, sem captura (comandos que respondem na hora).
 */
void capture_end(void);

/**
 * @brief Dispara uma captura com a janela dada. Chamar só depois de capture_try_begin() ter devolvido true.
 *        A vTaskCapture envia a resposta e libera para o próximo comando.
 * @param tof_samples  Leituras do ToF combinadas (1 a TOF_SAMPLES_MAX).
 */
void capture_trigger(const camera_window_t *window, int tof_samples);
