/**
 * @file status_led.h
 * @brief LED WS2812 da placa (STATUS_LED_GPIO): cor da placa (BOARD_LED_RGB) para distinguir A de B e estado.
 *
 * Mesmo driver do app_v2 (status_led.cpp), com os estados do firmware de calibração:
 *
 * | Estado      | Padrão                                  | Quando                                          |
 * |-------------|-----------------------------------------|-------------------------------------------------|
 * | LED_BOOT    | cor da placa piscando a 2 Hz            | até o fim da carga do ULD                       |
 * | LED_READY   | cor da placa fixa                       | ocioso                                          |
 * | LED_CAPTURE | apagado                                 | CAPTURE_FULL / CAPTURE_CROP (não reflete no tabuleiro) |
 * | LED_STREAM  | apagado                                 | STREAM, pelo mesmo motivo                       |
 * | LED_ERROR   | três piscadas vermelhas, depois ocioso  | captura ou stream com falha                     |
 *
 * IDENTIFY: a cor da placa pisca forte a 5 Hz por STATUS_LED_IDENTIFY_MS, por cima do estado, exceto em
 * LED_CAPTURE e LED_STREAM (o LED continua apagado na imagem).
 * Falha do driver só gera aviso no log: a calibração não depende do LED.
 */
#pragma once

#include "esp_err.h"

typedef enum {
    LED_BOOT = 0,
    LED_READY,
    LED_CAPTURE,
    LED_STREAM,
    LED_ERROR,
} status_led_state_t;

/**
 * @brief Configura o RMT e cria a vTaskLED, já em LED_BOOT.
 */
esp_err_t status_led_init(void);

/**
 * @brief Muda o estado. LED_ERROR volta sozinho ao ocioso depois das piscadas.
 */
void status_led_set(status_led_state_t state);

/**
 * @brief Volta ao ocioso: LED_READY, ou LED_BOOT se o sensor ainda não terminou a inicialização.
 */
void status_led_idle(void);

/**
 * @brief Marca o fim da inicialização do sensor no boot; sai de LED_BOOT se estiver nele.
 */
void status_led_boot_done(void);

/**
 * @brief Pisca o LED por STATUS_LED_IDENTIFY_MS (comando IDENTIFY).
 */
void status_led_identify(void);
