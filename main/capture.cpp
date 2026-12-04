#include "capture.h"

#include <string.h>
#include <atomic>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "app_config.h"
#include "l5cx.h"
#include "status_led.h"
#include "usb_link.h"

static const char *TAG = "capture";

static TaskHandle_t xCaptureTaskHandle = NULL;
static uint32_t s_capture_seq = 0;

static std::atomic<bool> s_busy{false};
// Escritos só entre capture_try_begin e capture_trigger
static camera_window_t s_window = {};
static int s_tof_samples = 1;

/** Par câmera + sensor de uma tentativa bem-sucedida */
typedef struct {
    uint8_t *jpeg;  ///< JPEG na PSRAM; quem recebe libera
    size_t jpeg_len;
    l5cx_result_t tof;
    int16_t skew_ms;
} capture_pair_t;

/**
 * Uma tentativa de captura simultânea. O sensor fica em ranging enquanto a câmera faz o ajuste e captura,
 * e a leitura usada é a mais próxima do instante do quadro.
 */
static usb_status_t capture_attempt(const camera_window_t *window, int tof_samples, capture_pair_t *pair)
{
    uint32_t seq = ++s_capture_seq;

    camera_request_capture(seq, window);
    esp_err_t tof_err = l5cx_start(L5CX_START_TIMEOUT_MS);

    camera_result_t photo = {};
    bool has_photo = camera_wait_result(seq, &photo, CAMERA_WARMUP_TIMEOUT_MS + CAMERA_CAPTURE_TIMEOUT_MS);

    if (has_photo && photo.err == ESP_OK && tof_err == ESP_OK) {
        uint32_t timeout_ms = L5CX_READ_TIMEOUT_MS + tof_samples * (1000 / L5CX_RANGING_FREQ_HZ);
        tof_err = l5cx_get_samples(photo.timestamp_us, tof_samples, timeout_ms, &pair->tof);
    }

    // O sensor volta ao sleep em qualquer desfecho; a câmera volta ao standby na própria tarefa
    l5cx_stop(L5CX_START_TIMEOUT_MS);

    if (!has_photo) {
        ESP_LOGW(TAG, "Timeout da câmera");
        return USB_STATUS_CAPTURE_FAILED;
    }
    if (photo.err != ESP_OK) {
        ESP_LOGW(TAG, "Falha da câmera: %s", esp_err_to_name(photo.err));
        return (photo.err == ESP_ERR_NO_MEM) ? USB_STATUS_NO_MEM : USB_STATUS_CAPTURE_FAILED;
    }
    if (tof_err != ESP_OK) {
        ESP_LOGW(TAG, "Falha do sensor: %s", esp_err_to_name(tof_err));
        heap_caps_free(photo.jpeg);
        return USB_STATUS_CAPTURE_FAILED;
    }

    int64_t skew_ms = (pair->tof.timestamp_us - photo.timestamp_us) / 1000;
    if (skew_ms > CAPTURE_MAX_SKEW_MS || skew_ms < -CAPTURE_MAX_SKEW_MS) {
        ESP_LOGW(TAG, "Defasagem de %d ms acima do limite de %d ms", (int)skew_ms, CAPTURE_MAX_SKEW_MS);
        heap_caps_free(photo.jpeg);
        return USB_STATUS_CAPTURE_FAILED;
    }

    pair->jpeg = photo.jpeg;
    pair->jpeg_len = photo.jpeg_len;
    pair->skew_ms = (int16_t)skew_ms;
    return USB_STATUS_OK;
}

static usb_status_t capture_run(const camera_window_t *window, int tof_samples)
{
    status_led_set(LED_CAPTURE); // apagado antes de a câmera sair do standby
    int64_t start_us = esp_timer_get_time();
    capture_pair_t pair = {};
    usb_status_t status = USB_STATUS_CAPTURE_FAILED;

    for (int attempt = 0; attempt <= CAPTURE_MAX_RETRIES; attempt++) {
        if ((esp_timer_get_time() - start_us) / 1000 > CAPTURE_DEADLINE_MS) {
            ESP_LOGW(TAG, "Prazo de %d ms esgotado", CAPTURE_DEADLINE_MS);
            break;
        }
        if (attempt > 0) {
            ESP_LOGW(TAG, "Nova tentativa de captura (%d de %d)", attempt, CAPTURE_MAX_RETRIES);
        }

        status = capture_attempt(window, tof_samples, &pair);
        if (status == USB_STATUS_OK || status == USB_STATUS_NO_MEM) {
            break;
        }
    }

    unsigned elapsed_ms = (unsigned)((esp_timer_get_time() - start_us) / 1000);
    esp_err_t err;
    if (status == USB_STATUS_OK) {
        ESP_LOGI(TAG, "Captura concluída em %u ms (defasagem %d ms, %u bytes, %d leituras do ToF)", elapsed_ms,
                 pair.skew_ms, (unsigned)pair.jpeg_len, pair.tof.samples);
        err = usb_link_send_frame(window, pair.skew_ms, pair.jpeg, pair.jpeg_len, &pair.tof);
        heap_caps_free(pair.jpeg);
    } else {
        ESP_LOGE(TAG, "Captura abortada com status %d após %u ms", status, elapsed_ms);
        err = usb_link_send_error(USB_KIND_FRAME, status);
    }
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "Falha ao enviar a resposta: %s", esp_err_to_name(err));
    }
    return status;
}

bool capture_try_begin(void)
{
    bool expected = false;
    return s_busy.compare_exchange_strong(expected, true);
}

void capture_end(void)
{
    s_busy = false;
}

void capture_trigger(const camera_window_t *window, int tof_samples)
{
    s_window = *window;
    s_tof_samples = tof_samples;
    xTaskNotifyGive(xCaptureTaskHandle);
}

static void vTaskCapture(void *pvParameters)
{
    while (1) {
        ulTaskNotifyTake(pdTRUE, portMAX_DELAY);

        camera_window_t window = s_window;
        usb_status_t status = capture_run(&window, s_tof_samples);
        if (status == USB_STATUS_OK) {
            status_led_idle();
        } else {
            status_led_set(LED_ERROR);
        }
        capture_end();
    }
}

esp_err_t capture_task_init(void)
{
    BaseType_t ret = xTaskCreatePinnedToCore(vTaskCapture, "vTaskCapture", 4096, NULL, 2, &xCaptureTaskHandle, 1);

    return (ret == pdPASS) ? ESP_OK : ESP_FAIL;
}
