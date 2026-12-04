#include "status_led.h"

#include <atomic>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "driver/rmt_tx.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "app_config.h"

static const char *TAG = "status_led";

// WS2812: 10 MHz (0,1 µs por tique). Bit 0 = 0,4 µs alto + 0,8 µs baixo; bit 1 = 0,8 µs alto + 0,4 µs baixo
#define LED_RMT_RESOLUTION_HZ  10000000
#define LED_T0H 4
#define LED_T0L 8
#define LED_T1H 8
#define LED_T1L 4

#define LED_BOOT_PERIOD_MS      500   // 2 Hz
#define LED_IDENTIFY_PERIOD_MS  200   // 5 Hz
#define LED_ERROR_BLINK_MS      300   // cada piscada: 150 ms aceso, 150 ms apagado
#define LED_ERROR_BLINKS        3

static rmt_channel_handle_t s_channel = NULL;
static rmt_encoder_handle_t s_encoder = NULL;
static std::atomic<int> s_state{LED_BOOT};
static std::atomic<int64_t> s_state_since_us{0};
static std::atomic<int64_t> s_identify_until_us{0};
static std::atomic<bool> s_boot_done{false};

static uint32_t scale_rgb(uint32_t rgb, float level)
{
    if (level <= 0.0f) {
        return 0;
    }
    uint32_t out = 0;
    for (int shift = 0; shift <= 16; shift += 8) {
        uint32_t c = (uint32_t)(((rgb >> shift) & 0xFF) * level + 0.5f);
        out |= (c > 255 ? 255 : c) << shift;
    }
    return out;
}

static esp_err_t led_write(uint32_t rgb)
{
    uint8_t grb[3] = {(uint8_t)(rgb >> 8), (uint8_t)(rgb >> 16), (uint8_t)rgb}; // o WS2812 recebe G, R, B
    rmt_transmit_config_t config = {};
    config.loop_count = 0;
    esp_err_t err = rmt_transmit(s_channel, s_encoder, grb, sizeof(grb), &config);
    if (err == ESP_OK) {
        err = rmt_tx_wait_all_done(s_channel, pdMS_TO_TICKS(50));
    }
    return err;
}

static uint32_t led_color(int64_t now_us)
{
    const float normal = STATUS_LED_BRIGHTNESS / 255.0f;
    int state = s_state;
    int64_t elapsed_ms = (now_us - s_state_since_us) / 1000;

    // Captura e stream: apagado, mesmo com IDENTIFY, para não refletir no tabuleiro nem tingir a imagem
    if (state == LED_CAPTURE || state == LED_STREAM) {
        return 0;
    }
    if (now_us < s_identify_until_us) {
        bool on = ((now_us / 1000) % LED_IDENTIFY_PERIOD_MS) < LED_IDENTIFY_PERIOD_MS / 2;
        return on ? scale_rgb(BOARD_LED_RGB, STATUS_LED_IDENTIFY_BRIGHTNESS / 255.0f) : 0;
    }

    switch (state) {
    case LED_BOOT:
        return ((now_us / 1000) % LED_BOOT_PERIOD_MS) < LED_BOOT_PERIOD_MS / 2 ? scale_rgb(BOARD_LED_RGB, normal) : 0;
    case LED_ERROR:
        if (elapsed_ms >= LED_ERROR_BLINKS * LED_ERROR_BLINK_MS) {
            int expected = LED_ERROR;
            if (s_state.compare_exchange_strong(expected, s_boot_done ? LED_READY : LED_BOOT)) {
                s_state_since_us = now_us;
            }
            return led_color(now_us);
        }
        return (elapsed_ms % LED_ERROR_BLINK_MS) < LED_ERROR_BLINK_MS / 2
                   ? scale_rgb(STATUS_LED_ERROR_RGB, STATUS_LED_IDENTIFY_BRIGHTNESS / 255.0f)
                   : 0;
    case LED_READY:
    default:
        return scale_rgb(BOARD_LED_RGB, normal);
    }
}

static void vTaskLED(void *pvParameters)
{
    uint32_t shown = 0xFFFFFFFFu; // força a primeira escrita
    while (1) {
        uint32_t color = led_color(esp_timer_get_time());
        if (color != shown) {
            if (led_write(color) == ESP_OK) {
                shown = color;
            }
        }
        vTaskDelay(pdMS_TO_TICKS(STATUS_LED_PERIOD_MS));
    }
}

void status_led_set(status_led_state_t state)
{
    s_state = state;
    s_state_since_us = esp_timer_get_time();
}

void status_led_idle(void)
{
    status_led_set(s_boot_done ? LED_READY : LED_BOOT);
}

void status_led_boot_done(void)
{
    s_boot_done = true;
    int expected = LED_BOOT;
    if (s_state.compare_exchange_strong(expected, LED_READY)) {
        s_state_since_us = esp_timer_get_time();
    }
}

void status_led_identify(void)
{
    s_identify_until_us = esp_timer_get_time() + (int64_t)STATUS_LED_IDENTIFY_MS * 1000;
    ESP_LOGI(TAG, "IDENTIFY: placa %s", BOARD_NAME);
}

esp_err_t status_led_init(void)
{
    s_state_since_us = esp_timer_get_time();

    rmt_tx_channel_config_t channel_config = {};
    channel_config.gpio_num = (gpio_num_t)STATUS_LED_GPIO;
    channel_config.clk_src = RMT_CLK_SRC_DEFAULT;
    channel_config.resolution_hz = LED_RMT_RESOLUTION_HZ;
    channel_config.mem_block_symbols = 48;
    channel_config.trans_queue_depth = 2;
    esp_err_t err = rmt_new_tx_channel(&channel_config, &s_channel);
    if (err != ESP_OK) {
        ESP_LOGW(TAG, "Canal RMT do LED: %s (seguindo sem LED)", esp_err_to_name(err));
        return err;
    }

    rmt_bytes_encoder_config_t encoder_config = {};
    encoder_config.bit0.level0 = 1;
    encoder_config.bit0.duration0 = LED_T0H;
    encoder_config.bit0.level1 = 0;
    encoder_config.bit0.duration1 = LED_T0L;
    encoder_config.bit1.level0 = 1;
    encoder_config.bit1.duration0 = LED_T1H;
    encoder_config.bit1.level1 = 0;
    encoder_config.bit1.duration1 = LED_T1L;
    encoder_config.flags.msb_first = 1;
    err = rmt_new_bytes_encoder(&encoder_config, &s_encoder);
    if (err == ESP_OK) {
        err = rmt_enable(s_channel);
    }
    if (err != ESP_OK) {
        ESP_LOGW(TAG, "Codificador do LED: %s (seguindo sem LED)", esp_err_to_name(err));
        return err;
    }

    // Prioridade mínima, no core 0 (o core 1 é da captura)
    BaseType_t ret = xTaskCreatePinnedToCore(vTaskLED, "vTaskLED", 3072, NULL, 1, NULL, 0);
    if (ret != pdPASS) {
        ESP_LOGW(TAG, "Não foi possível criar a vTaskLED (seguindo sem LED)");
        return ESP_FAIL;
    }
    ESP_LOGI(TAG, "LED no GPIO %d, placa %s (cor 0x%06X)", STATUS_LED_GPIO, BOARD_NAME, (unsigned)BOARD_LED_RGB);
    return ESP_OK;
}
