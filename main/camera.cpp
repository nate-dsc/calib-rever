#include "camera.h"

#include <string.h>
#include <atomic>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/queue.h"
#include "freertos/semphr.h"
#include "esp_camera.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "app_config.h"
#include "board_calib.h"

static const char *TAG = "camera";

/* Registrador SYSTEM_CTROL0 do OV5640: bit 6 = software power down */
#define OV5640_REG_SYSTEM_CTRL0   0x3008
#define OV5640_SYSTEM_STANDBY     0x42
#define OV5640_SYSTEM_STREAMING   0x02

typedef enum {
    CAMERA_REQ_NONE,
    CAMERA_REQ_CAPTURE,
    CAMERA_REQ_STREAM,
    CAMERA_REQ_STOP,
} camera_request_type_t;

typedef struct {
    camera_request_type_t type;
    uint32_t seq;
    camera_window_t window;
    int quality;  ///< Só no stream
} camera_request_t;

static QueueHandle_t xCameraRequestQueue = NULL;
static QueueHandle_t xCameraResultQueue = NULL;
static QueueHandle_t xCameraStreamQueue = NULL;  ///< Quadro mais recente do stream (1 posição)
static SemaphoreHandle_t xCameraStopDone = NULL;

/* Pedido cujo resultado ainda é esperado; resultados de outros pedidos são liberados */
static std::atomic<uint32_t> s_wanted_seq{0};
static std::atomic<uint32_t> s_stream_dropped{0};

static bool s_is_initialized = false;
static bool s_has_window = false;
static camera_window_t s_window = {};
static int s_quality = CALIB_JPEG_QUALITY;  ///< Qualidade configurada no sensor
static std::atomic<bool> s_reconfigure{false}; ///< Calibração mudou: reaplicar a janela (e os flips) no próximo uso

static esp_err_t camera_set_standby(bool standby)
{
    sensor_t *s = esp_camera_sensor_get();
    if (!s || !s->set_reg) {
        return ESP_ERR_INVALID_STATE;
    }

    int ret = s->set_reg(s, OV5640_REG_SYSTEM_CTRL0, 0xFF, standby ? OV5640_SYSTEM_STANDBY : OV5640_SYSTEM_STREAMING);
    return (ret == 0) ? ESP_OK : ESP_FAIL;
}

/**
 * Janela src_w x src_h com canto em (start_x, start_y) na área útil do sensor, escalada para out_w x out_h
 * pelo próprio sensor. A janela endereçada inclui as margens que o ISP descarta dos dois lados.
 * Mesma fórmula e mesmas constantes do camera_hw_init do app_v2.
 * (start_x, start_y) está no referencial da imagem entregue (já com os flips). Os registradores de janela do
 * OV5640 endereçam a matriz física: com flip, a âncora é refletida antes de ir para o sensor.
 */
static esp_err_t camera_set_window(int start_x, int start_y, int src_w, int src_h, int out_w, int out_h)
{
    sensor_t *s = esp_camera_sensor_get();
    if (!s || !s->set_res_raw) {
        return ESP_ERR_INVALID_STATE;
    }

    // Flips da calibração em uso (NVS ou board_config.h), os mesmos que o app_v2 aplica: reaplicados a cada janela
    const board_calib_t *calib = board_calib_get();
    int sensor_x = calib->camera_hflip ? (CAMERA_SENSOR_WIDTH - start_x - src_w) : start_x;
    int sensor_y = calib->camera_vflip ? (CAMERA_SENSOR_HEIGHT - start_y - src_h) : start_y;
    int end_x = sensor_x + src_w + 2 * OV5640_ISP_OFFSET_X - 1;
    int end_y = sensor_y + src_h + 2 * OV5640_ISP_OFFSET_Y - 1;
    bool scale = (src_w != out_w) || (src_h != out_h);

    int sensor_ret = s->set_res_raw(s, sensor_x, sensor_y, end_x, end_y, OV5640_ISP_OFFSET_X, OV5640_ISP_OFFSET_Y,
                                    OV5640_TOTAL_X, OV5640_TOTAL_Y, out_w, out_h, scale, false);
    sensor_ret |= s->set_vflip(s, calib->camera_vflip);
    sensor_ret |= s->set_hmirror(s, calib->camera_hflip);
    sensor_ret |= s->set_quality(s, CALIB_JPEG_QUALITY);
    if (sensor_ret != 0) {
        ESP_LOGE(TAG, "Falha ao configurar a janela %dx%d em (%d, %d)", src_w, src_h, start_x, start_y);
        return ESP_FAIL;
    }
    s_quality = CALIB_JPEG_QUALITY;

    ESP_LOGI(TAG, "Janela %dx%d em (%d, %d) -> %dx%d", src_w, src_h, start_x, start_y, out_w, out_h);
    return ESP_OK;
}

static esp_err_t camera_hw_init(void)
{
    camera_config_t config = {};
    config.ledc_channel = LEDC_CHANNEL_0;
    config.ledc_timer = LEDC_TIMER_0;
    config.pin_d0 = CAM_PIN_D0;
    config.pin_d1 = CAM_PIN_D1;
    config.pin_d2 = CAM_PIN_D2;
    config.pin_d3 = CAM_PIN_D3;
    config.pin_d4 = CAM_PIN_D4;
    config.pin_d5 = CAM_PIN_D5;
    config.pin_d6 = CAM_PIN_D6;
    config.pin_d7 = CAM_PIN_D7;
    config.pin_xclk = CAM_PIN_XCLK;
    config.pin_pclk = CAM_PIN_PCLK;
    config.pin_vsync = CAM_PIN_VSYNC;
    config.pin_href = CAM_PIN_HREF;
    config.pin_sccb_sda = CAM_PIN_SIOD;
    config.pin_sccb_scl = CAM_PIN_SIOC;
    config.pin_pwdn = CAM_PIN_PWDN;
    config.pin_reset = CAM_PIN_RESET;
    config.xclk_freq_hz = CAMERA_XCLK_HZ;
    config.frame_size = FRAMESIZE_UXGA; // só dimensiona o framebuffer; a janela real é a de set_res_raw
    config.pixel_format = PIXFORMAT_JPEG;
    // Dois framebuffers: com um só, o driver perde o quadro seguinte enquanto o anterior não volta, e o stream
    // fica na metade da taxa do sensor. Os quadros de ajuste de camera_begin descartam o que sobrar no driver.
    config.grab_mode = CAMERA_GRAB_LATEST;
    config.fb_location = CAMERA_FB_IN_PSRAM;
    config.jpeg_quality = CALIB_JPEG_QUALITY;
    config.fb_count = 2;

    esp_err_t ret = esp_camera_init(&config);
    if (ret != ESP_OK) {
        ESP_LOGE(TAG, "Falha init driver: %s", esp_err_to_name(ret));
        return ret;
    }

    sensor_t *s = esp_camera_sensor_get();
    if (!s || !s->set_res_raw) {
        ESP_LOGE(TAG, "Sensor sem suporte a janela customizada");
        esp_camera_deinit();
        return ESP_ERR_NOT_SUPPORTED;
    }

    // Janela inicial: sensor inteiro, como no CAPTURE_FULL
    ret = camera_set_window(0, 0, CAMERA_SENSOR_WIDTH, CAMERA_SENSOR_HEIGHT, CALIB_FULL_WIDTH, CALIB_FULL_HEIGHT);
    if (ret != ESP_OK) {
        esp_camera_deinit();
        return ret;
    }
    s_window = {0, 0, CAMERA_SENSOR_WIDTH, CAMERA_SENSOR_HEIGHT, CALIB_FULL_WIDTH, CALIB_FULL_HEIGHT};
    s_has_window = true;

    return ESP_OK;
}

static esp_err_t camera_ensure_initialized(void)
{
    if (s_is_initialized) {
        return ESP_OK;
    }

    esp_err_t ret = camera_hw_init();
    if (ret == ESP_OK) {
        s_is_initialized = true;
    }
    return ret;
}

/**
 * Derruba o driver depois de uma falha, para a próxima captura reinicializar o sensor do zero.
 */
static void camera_force_reinit(void)
{
    if (s_is_initialized) {
        camera_set_standby(true);
        esp_camera_deinit();
        s_is_initialized = false;
        s_has_window = false;
    }
}

static uint16_t read_be16(const uint8_t *p)
{
    return (uint16_t)((p[0] << 8) | p[1]);
}

#define JPEG_EOI_SEARCH 64 ///< Bytes do fim do quadro em que o EOI é procurado (o resto é preenchimento)

/**
 * Confere se o quadro é um JPEG completo (SOI no início, EOI no fim) e lê as dimensões do SOF.
 * Um quadro que estourou o framebuffer chega sem EOI; um quadro antigo, com a janela anterior,
 * chega com outras dimensões.
 * @param len  Entrada: tamanho do quadro. Saída: tamanho até o EOI, inclusive.
 */
static bool jpeg_check(const uint8_t *buf, size_t *len, uint16_t *width, uint16_t *height)
{
    if (*len < 4 || buf[0] != 0xFF || buf[1] != 0xD8) {
        return false;
    }

    size_t stop = (*len > JPEG_EOI_SEARCH) ? *len - JPEG_EOI_SEARCH : 2;
    size_t end = 0;
    for (size_t i = *len - 2; i >= stop; i--) {
        if (buf[i] == 0xFF && buf[i + 1] == 0xD9) {
            end = i + 2;
            break;
        }
    }
    if (end == 0) {
        return false;
    }
    *len = end;

    size_t i = 2;
    while (i + 4 <= end) {
        if (buf[i] != 0xFF) {
            return false;
        }
        uint8_t marker = buf[i + 1];
        if (marker == 0xFF) { // preenchimento
            i++;
            continue;
        }
        if (marker == 0x01 || (marker >= 0xD0 && marker <= 0xD7)) { // marcadores sem segmento
            i += 2;
            continue;
        }
        if (marker == 0xDA || marker == 0xD9) { // início dos dados (SOS) sem SOF antes
            return false;
        }
        uint16_t seg_len = read_be16(buf + i + 2);
        if (marker >= 0xC0 && marker <= 0xC3) {
            if (i + 9 > end) {
                return false;
            }
            *height = read_be16(buf + i + 5);
            *width = read_be16(buf + i + 7);
            return true;
        }
        i += 2 + seg_len;
    }
    return false;
}

static bool window_equal(const camera_window_t *a, const camera_window_t *b)
{
    return memcmp(a, b, sizeof(camera_window_t)) == 0;
}


/**
 * Prepara uma captura ou um stream: aplica a janela e a qualidade, sai do standby e descarta os quadros de ajuste.
 * Em falha, o driver é derrubado para a próxima tentativa reinicializar o sensor.
 */
static esp_err_t camera_begin(const camera_window_t *window, int quality)
{
    esp_err_t ret = camera_ensure_initialized();
    if (ret != ESP_OK) {
        return ret;
    }

    // A janela é trocada com o sensor em standby; os quadros seguintes à troca são descartados abaixo
    int discard = CAMERA_WARMUP_FRAMES;
    if (s_reconfigure.exchange(false)) {
        s_has_window = false; // flips novos: set_vflip/set_hmirror só são chamados junto com a janela
    }
    if (!s_has_window || !window_equal(&s_window, window)) {
        ret = camera_set_window(window->start_x, window->start_y, window->src_w, window->src_h,
                                window->out_w, window->out_h);
        if (ret != ESP_OK) {
            camera_force_reinit();
            return ret;
        }
        s_window = *window;
        s_has_window = true;
        discard += CAMERA_WINDOW_SETTLE_FRAMES;
    }

    if (quality != s_quality) {
        sensor_t *s = esp_camera_sensor_get();
        if (s->set_quality(s, quality) != 0) {
            ESP_LOGE(TAG, "Falha ao configurar a qualidade %d", quality);
            camera_force_reinit();
            return ESP_FAIL;
        }
        s_quality = quality;
    }

    ret = camera_set_standby(false);
    if (ret != ESP_OK) {
        ESP_LOGE(TAG, "Falha ao sair do standby");
        camera_force_reinit();
        return ret;
    }

    // Quadros de ajuste: exposição, ganho e balanço de branco convergem com o sensor em streaming.
    // O primeiro quadro ainda pode ser o que ficou no driver antes do standby.
    int64_t warmup_start = esp_timer_get_time();
    for (int i = 0; i < discard; i++) {
        if ((esp_timer_get_time() - warmup_start) / 1000 >= CAMERA_WARMUP_TIMEOUT_MS) {
            ESP_LOGW(TAG, "Ajuste interrompido em %d de %d quadros", i, discard);
            break;
        }
        camera_fb_t *discarded = esp_camera_fb_get();
        if (!discarded) {
            ESP_LOGE(TAG, "Sem quadros durante o ajuste");
            camera_force_reinit();
            return ESP_ERR_TIMEOUT;
        }
        esp_camera_fb_return(discarded);
    }
    return ESP_OK;
}

/**
 * Pega um quadro, confere e copia o JPEG para a PSRAM. O framebuffer volta ao driver na hora.
 * @return ESP_OK, ESP_ERR_TIMEOUT sem quadro, ESP_ERR_INVALID_SIZE se truncado ou de outro tamanho,
 *         ESP_ERR_NO_MEM sem PSRAM para a cópia.
 */
static esp_err_t camera_grab(const camera_window_t *window, camera_result_t *result)
{
    camera_fb_t *fb = esp_camera_fb_get();
    if (!fb) {
        ESP_LOGE(TAG, "Falha na captura.");
        return ESP_ERR_TIMEOUT;
    }

    uint16_t width = 0;
    uint16_t height = 0;
    size_t jpeg_len = fb->len;
    if (fb->format != PIXFORMAT_JPEG || !jpeg_check(fb->buf, &jpeg_len, &width, &height)) {
        ESP_LOGE(TAG, "Quadro inválido ou truncado (%u bytes)", (unsigned int)fb->len);
        esp_camera_fb_return(fb);
        return ESP_ERR_INVALID_SIZE;
    }
    if (width != window->out_w || height != window->out_h) {
        ESP_LOGE(TAG, "Quadro %ux%u, esperado %ux%u", width, height, window->out_w, window->out_h);
        esp_camera_fb_return(fb);
        return ESP_ERR_INVALID_SIZE;
    }

    // O framebuffer é do driver: copia o JPEG para ele ficar disponível até o envio
    esp_err_t ret = ESP_OK;
    uint8_t *jpeg = (uint8_t *)heap_caps_malloc(jpeg_len, MALLOC_CAP_SPIRAM);
    if (jpeg) {
        memcpy(jpeg, fb->buf, jpeg_len);
        result->jpeg = jpeg;
        result->jpeg_len = jpeg_len;
        result->timestamp_us = (int64_t)fb->timestamp.tv_sec * 1000000LL + fb->timestamp.tv_usec;
    } else {
        ESP_LOGE(TAG, "Sem PSRAM para a cópia do JPEG (%u bytes)", (unsigned int)jpeg_len);
        ret = ESP_ERR_NO_MEM;
    }

    esp_camera_fb_return(fb);
    return ret;
}

static esp_err_t camera_capture(const camera_window_t *window, camera_result_t *result)
{
    esp_err_t ret = camera_begin(window, CALIB_JPEG_QUALITY);
    if (ret != ESP_OK) {
        return ret;
    }

    ret = camera_grab(window, result);
    if (ret == ESP_OK) {
        ESP_LOGI(TAG, "Foto %ux%u capturada (%u bytes).", window->out_w, window->out_h,
                 (unsigned int)result->jpeg_len);
    } else if (ret == ESP_ERR_TIMEOUT) {
        camera_force_reinit();
        return ret;
    }

    if (camera_set_standby(true) != ESP_OK) {
        ESP_LOGW(TAG, "Falha ao entrar em standby");
        camera_force_reinit();
    }

    return ret;
}

/**
 * Publica o quadro mais recente do stream. Um quadro que ninguém pegou é liberado e contado como descartado.
 */
static void camera_stream_publish(camera_result_t *result)
{
    camera_result_t stale;
    if (xQueueReceive(xCameraStreamQueue, &stale, 0) == pdTRUE) {
        heap_caps_free(stale.jpeg);
        s_stream_dropped++;
    }
    xQueueSend(xCameraStreamQueue, result, 0);
}

/**
 * Stream: quadros seguidos até chegar outro pedido. Cada quadro é publicado em xCameraStreamQueue;
 * uma falha é publicada como resultado com err != ESP_OK e encerra o stream.
 * @param next  Saída: pedido que interrompeu o stream.
 * @return true se o stream terminou por um pedido (em next), false por falha.
 */
static bool camera_stream_run(const camera_window_t *window, int quality, camera_request_t *next)
{
    uint32_t seq = 0;
    int failures = 0;
    esp_err_t ret = camera_begin(window, quality);
    if (ret == ESP_OK) {
        ESP_LOGI(TAG, "Stream %ux%u, qualidade %d", window->out_w, window->out_h, quality);
    }

    while (ret == ESP_OK) {
        if (xQueueReceive(xCameraRequestQueue, next, 0) == pdTRUE) {
            if (camera_set_standby(true) != ESP_OK) {
                ESP_LOGW(TAG, "Falha ao entrar em standby");
                camera_force_reinit();
            }
            return true;
        }

        camera_result_t result = {};
        esp_err_t grab = camera_grab(window, &result);
        if (grab == ESP_OK) {
            failures = 0;
            result.seq = ++seq;
            result.err = ESP_OK;
            camera_stream_publish(&result);
        } else if (grab == ESP_ERR_NO_MEM || ++failures >= CAMERA_STREAM_MAX_FAILURES) {
            ret = grab;
        }
    }

    ESP_LOGE(TAG, "Stream interrompido: %s", esp_err_to_name(ret));
    camera_force_reinit();
    camera_result_t failure = {};
    failure.err = ret;
    camera_stream_publish(&failure);
    return false;
}

void camera_request_capture(uint32_t seq, const camera_window_t *window)
{
    // Libera resultados que tenham sobrado de pedidos abandonados
    camera_result_t stale;
    while (xQueueReceive(xCameraResultQueue, &stale, 0) == pdTRUE) {
        heap_caps_free(stale.jpeg);
    }

    camera_request_t request = {};
    request.type = CAMERA_REQ_CAPTURE;
    request.seq = seq;
    request.window = *window;

    s_wanted_seq = seq;
    xQueueOverwrite(xCameraRequestQueue, &request);
}

bool camera_wait_result(uint32_t seq, camera_result_t *result, uint32_t timeout_ms)
{
    int64_t deadline_us = esp_timer_get_time() + (int64_t)timeout_ms * 1000;

    while (1) {
        int64_t remaining_us = deadline_us - esp_timer_get_time();
        TickType_t wait = (remaining_us > 0) ? pdMS_TO_TICKS(remaining_us / 1000) : 0;

        if (xQueueReceive(xCameraResultQueue, result, wait) != pdTRUE) {
            // Desiste do pedido: se o resultado ainda chegar, a própria tarefa da câmera o libera
            s_wanted_seq = 0;
            return false;
        }
        if (result->seq == seq) {
            return true;
        }
        heap_caps_free(result->jpeg); // resultado atrasado de um pedido anterior
    }
}

static void camera_stream_drain(void)
{
    camera_result_t stale;
    while (xQueueReceive(xCameraStreamQueue, &stale, 0) == pdTRUE) {
        heap_caps_free(stale.jpeg);
    }
}

void camera_stream_start(const camera_window_t *window, int quality)
{
    camera_stream_drain();
    s_stream_dropped = 0;

    camera_request_t request = {};
    request.type = CAMERA_REQ_STREAM;
    request.window = *window;
    request.quality = quality;
    xQueueOverwrite(xCameraRequestQueue, &request);
}

bool camera_stream_take(camera_result_t *result, uint32_t timeout_ms)
{
    return xQueueReceive(xCameraStreamQueue, result, pdMS_TO_TICKS(timeout_ms)) == pdTRUE;
}

esp_err_t camera_stream_stop(uint32_t timeout_ms)
{
    xSemaphoreTake(xCameraStopDone, 0); // confirmação que tenha sobrado

    camera_request_t request = {};
    request.type = CAMERA_REQ_STOP;
    xQueueOverwrite(xCameraRequestQueue, &request);

    bool done = xSemaphoreTake(xCameraStopDone, pdMS_TO_TICKS(timeout_ms)) == pdTRUE;
    camera_stream_drain();
    return done ? ESP_OK : ESP_ERR_TIMEOUT;
}

uint32_t camera_stream_dropped(void)
{
    return s_stream_dropped;
}

void camera_request_reconfigure(void)
{
    s_reconfigure = true;
}

static void vTaskCamera(void *pvParameters)
{
    // Inicializa já no boot para a primeira captura não pagar esse tempo; em falha, tenta de novo na captura
    if (camera_ensure_initialized() == ESP_OK) {
        camera_set_standby(true);
    }

    while (1) {
        camera_request_t request = {};
        xQueueReceive(xCameraRequestQueue, &request, portMAX_DELAY);

        // Um stream termina quando chega outro pedido, que é atendido em seguida
        while (request.type == CAMERA_REQ_STREAM) {
            camera_request_t next = {};
            if (!camera_stream_run(&request.window, request.quality, &next)) {
                next.type = CAMERA_REQ_NONE;
            }
            request = next;
        }

        if (request.type == CAMERA_REQ_STOP) {
            xSemaphoreGive(xCameraStopDone);
        } else if (request.type == CAMERA_REQ_CAPTURE) {
            camera_result_t result = {};
            result.seq = request.seq;
            result.err = camera_capture(&request.window, &result);

            if (s_wanted_seq != request.seq || xQueueSend(xCameraResultQueue, &result, 0) != pdTRUE) {
                heap_caps_free(result.jpeg); // ninguém mais espera este resultado
            }
        }
    }
}

esp_err_t camera_task_init(void)
{
    xCameraRequestQueue = xQueueCreate(1, sizeof(camera_request_t));
    xCameraResultQueue = xQueueCreate(1, sizeof(camera_result_t));
    xCameraStreamQueue = xQueueCreate(1, sizeof(camera_result_t));
    xCameraStopDone = xSemaphoreCreateBinary();
    if (!xCameraRequestQueue || !xCameraResultQueue || !xCameraStreamQueue || !xCameraStopDone) {
        ESP_LOGE(TAG, "Não foi possível criar as filas da câmera");
        return ESP_ERR_NO_MEM;
    }

    BaseType_t ret = xTaskCreatePinnedToCore(vTaskCamera, "vTaskCamera", 4096, NULL, 2, NULL, 0);

    return (ret == pdPASS) ? ESP_OK : ESP_FAIL;
}
