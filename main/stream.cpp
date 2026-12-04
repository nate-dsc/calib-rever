#include "stream.h"

#include <atomic>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "app_config.h"
#include "capture.h"
#include "l5cx.h"
#include "status_led.h"
#include "usb_link.h"

static const char *TAG = "stream";

typedef struct __attribute__((packed)) {
    uint32_t frame_id;
    uint32_t t_ms;
    uint16_t img_w;
    uint16_t img_h;
    uint32_t total_len;
    uint32_t offset;
} stream_jpeg_header_t;

typedef struct __attribute__((packed)) {
    uint32_t tof_id;
    uint32_t t_ms;
} stream_tof_header_t;

typedef struct __attribute__((packed)) {
    uint32_t frames;
    uint32_t tof_frames;
    uint32_t frames_dropped;
} stream_end_t;

static TaskHandle_t xStreamTaskHandle = NULL;

static std::atomic<bool> s_active{false};
static std::atomic<bool> s_stop_requested{false};
// Escritos só entre capture_try_begin e stream_trigger
static camera_window_t s_window = {};
static int s_quality = CALIB_JPEG_QUALITY;

static esp_err_t stream_send_tof(uint32_t tof_id, const l5cx_frame_t *tof)
{
    stream_tof_header_t header = {
        .tof_id = tof_id,
        .t_ms = (uint32_t)(tof->timestamp_us / 1000),
    };
    usb_segment_t segments[] = {
        {&header, sizeof(header)},
        {tof->distance_mm, sizeof(tof->distance_mm)},
        {tof->target_status, sizeof(tof->target_status)},
    };
    return usb_link_send_stream(USB_KIND_STREAM_TOF, USB_STATUS_OK, segments, 3);
}

static esp_err_t stream_send_chunk(uint32_t frame_id, const camera_result_t *photo, size_t offset, size_t len)
{
    stream_jpeg_header_t header = {
        .frame_id = frame_id,
        .t_ms = (uint32_t)(photo->timestamp_us / 1000),
        .img_w = s_window.out_w,
        .img_h = s_window.out_h,
        .total_len = (uint32_t)photo->jpeg_len,
        .offset = (uint32_t)offset,
    };
    usb_segment_t segments[] = {
        {&header, sizeof(header)},
        {photo->jpeg + offset, len},
    };
    return usb_link_send_stream(USB_KIND_STREAM_JPEG, USB_STATUS_OK, segments, 2);
}

static void stream_send_end(usb_status_t status, const stream_end_t *counters)
{
    usb_segment_t segment = {counters, sizeof(*counters)};
    if (usb_link_send_stream(USB_KIND_STREAM_END, status, &segment, 1) != ESP_OK) {
        ESP_LOGW(TAG, "STREAM_END não enviado (host não está lendo)");
    }
}

void stream_send_idle_end(void)
{
    stream_end_t counters = {};
    stream_send_end(USB_STATUS_OK, &counters);
}

/**
 * Laço do stream: a cada volta envia a leitura nova do ToF, se houver, e um pedaço do JPEG em andamento.
 * Um JPEG que chega enquanto outro é enviado espera; se chegar outro, o da espera é descartado pela câmera.
 */
static usb_status_t stream_run(void)
{
    int64_t start_us = esp_timer_get_time();
    stream_end_t counters = {};
    usb_status_t status = USB_STATUS_OK;
    const char *reason = "STOP";

    esp_err_t err = l5cx_start(L5CX_START_TIMEOUT_MS);
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "ToF não iniciou: %s", esp_err_to_name(err));
        l5cx_stop(L5CX_START_TIMEOUT_MS);
        stream_send_end(USB_STATUS_CAPTURE_FAILED, &counters);
        return USB_STATUS_CAPTURE_FAILED;
    }
    camera_stream_start(&s_window, s_quality);

    camera_result_t photo = {};
    bool sending = false;
    size_t offset = 0;
    int64_t last_tof_us = start_us;
    int64_t last_photo_us = start_us;

    while (1) {
        int64_t now_us = esp_timer_get_time();
        if (s_stop_requested) {
            break;
        }
        if ((now_us - start_us) / 1000000 >= STREAM_MAX_S) {
            status = USB_STATUS_TIME_LIMIT;
            reason = "tempo máximo";
            break;
        }
        // O primeiro quadro só chega depois do ajuste da câmera
        if ((now_us - last_photo_us) / 1000 > CAMERA_WARMUP_TIMEOUT_MS + STREAM_CAMERA_TIMEOUT_MS) {
            status = USB_STATUS_CAPTURE_FAILED;
            reason = "câmera sem quadros";
            break;
        }
        if ((now_us - last_tof_us) / 1000 > STREAM_TOF_TIMEOUT_MS) {
            status = USB_STATUS_CAPTURE_FAILED;
            reason = "ToF sem leituras";
            break;
        }

        bool idle = true;

        l5cx_frame_t tof;
        if (l5cx_get_latest(last_tof_us, &tof) == ESP_OK) {
            last_tof_us = tof.timestamp_us;
            idle = false;
            if (stream_send_tof(counters.tof_frames, &tof) != ESP_OK) {
                reason = "host parou de ler";
                break;
            }
            counters.tof_frames++;
        }

        if (!sending && camera_stream_take(&photo, 0)) {
            if (photo.err != ESP_OK) {
                status = (photo.err == ESP_ERR_NO_MEM) ? USB_STATUS_NO_MEM : USB_STATUS_CAPTURE_FAILED;
                reason = "falha da câmera";
                break;
            }
            sending = true;
            offset = 0;
            last_photo_us = esp_timer_get_time();
        }

        if (sending) {
            idle = false;
            size_t len = photo.jpeg_len - offset;
            if (len > STREAM_CHUNK_BYTES) {
                len = STREAM_CHUNK_BYTES;
            }
            if (stream_send_chunk(counters.frames, &photo, offset, len) != ESP_OK) {
                reason = "host parou de ler";
                break;
            }
            offset += len;
            if (offset == photo.jpeg_len) {
                heap_caps_free(photo.jpeg);
                photo.jpeg = NULL;
                sending = false;
                counters.frames++;
            }
        }

        if (idle) {
            vTaskDelay(pdMS_TO_TICKS(STREAM_IDLE_MS));
        }
    }

    if (sending) {
        heap_caps_free(photo.jpeg);
    }
    if (camera_stream_stop(STREAM_STOP_TIMEOUT_MS) != ESP_OK) {
        ESP_LOGW(TAG, "A câmera não confirmou o fim do stream");
    }
    l5cx_stop(L5CX_START_TIMEOUT_MS);
    counters.frames_dropped = camera_stream_dropped();

    float elapsed_s = (esp_timer_get_time() - start_us) / 1e6f;
    ESP_LOGI(TAG, "Fim (%s) após %.1f s: %u quadros (%.1f/s), %u leituras do ToF, %u quadros descartados", reason,
             elapsed_s, (unsigned)counters.frames, counters.frames / elapsed_s, (unsigned)counters.tof_frames,
             (unsigned)counters.frames_dropped);
    stream_send_end(status, &counters);
    return status;
}

static void vTaskStream(void *pvParameters)
{
    while (1) {
        ulTaskNotifyTake(pdTRUE, portMAX_DELAY);

        status_led_set(LED_STREAM); // apagado durante o stream
        usb_status_t status = stream_run();
        if (status == USB_STATUS_OK || status == USB_STATUS_TIME_LIMIT) {
            status_led_idle();
        } else {
            status_led_set(LED_ERROR);
        }
        s_active = false;
        capture_end();
    }
}

void stream_trigger(const camera_window_t *window, int quality)
{
    s_window = *window;
    s_quality = quality;
    s_stop_requested = false;
    s_active = true;
    xTaskNotifyGive(xStreamTaskHandle);
}

bool stream_request_stop(void)
{
    if (!s_active) {
        return false;
    }
    s_stop_requested = true;
    return true;
}

esp_err_t stream_task_init(void)
{
    BaseType_t ret = xTaskCreatePinnedToCore(vTaskStream, "vTaskStream", 4096, NULL, 2, &xStreamTaskHandle, 1);

    return (ret == pdPASS) ? ESP_OK : ESP_FAIL;
}
