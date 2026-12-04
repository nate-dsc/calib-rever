#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "app_config.h"
#include "board_calib.h"
#include "camera.h"
#include "capture.h"
#include "l5cx.h"
#include "status_led.h"
#include "stream.h"
#include "usb_link.h"

static const char *TAG = "main";

static esp_err_t app_init(void)
{
    esp_err_t ret = camera_task_init();
    if (ret != ESP_OK) {
        ESP_LOGE(TAG, "Não foi possível iniciar a tarefa da câmera.");
        return ret;
    }

    ret = l5cx_task_init();
    if (ret != ESP_OK) {
        ESP_LOGE(TAG, "Não foi possível iniciar a tarefa do L5CX.");
        return ret;
    }

    ret = capture_task_init();
    if (ret != ESP_OK) {
        ESP_LOGE(TAG, "Não foi possível iniciar a tarefa de captura.");
        return ret;
    }

    ret = stream_task_init();
    if (ret != ESP_OK) {
        ESP_LOGE(TAG, "Não foi possível iniciar a tarefa do stream.");
        return ret;
    }

    // Por último: só aceita comandos quando o resto já existe
    ret = usb_link_task_init();
    if (ret != ESP_OK) {
        ESP_LOGE(TAG, "Não foi possível iniciar a tarefa do USB.");
        return ret;
    }

    return ESP_OK;
}

extern "C" void app_main(void)
{
    board_calib_init(); // antes da câmera: os flips dela vêm da calibração em uso (NVS ou board_config.h)
    ESP_LOGI(TAG, "%s, placa %s (calibração %u, %s). PSRAM livre: %u bytes", CALIB_FIRMWARE_VERSION, BOARD_NAME,
             (unsigned)board_calib_get()->calib_id,
             board_calib_source() == BOARD_CALIB_SOURCE_NVS ? "NVS" : "board_config.h",
             (unsigned)heap_caps_get_free_size(MALLOC_CAP_SPIRAM));
    status_led_init(); // falha só gera aviso: a calibração não depende do LED

    ESP_ERROR_CHECK(app_init());

    ESP_LOGI(TAG, "Pronto. Comandos: INFO, IDENTIFY, CAPTURE_FULL, CAPTURE_CROP <x> <y> <lado>, BENCH <kB>, STREAM [800|1600] [q], STOP");
}
